! From the tree of a Fortran program with all names and types to the intermediate representation: procedures and statements.
module fortran_output
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: spelling, token, statement, statement_of, k_integer, k_name
  use names, only: enter_text
  use expressions, only: is_symbol
  use messages, only: keeps_file_calls, accepts_all, default_integer, default_real, default_double, makes_objects, rule_elsewhere
  use fortran_layout, only: object_record, f_box
  use fortran_layout, only: is_fixed_result, has_final, needs_free, storage
  use fortran_layout, only: group_limit, is_elsewhere, is_in_instance, is_in_module, is_same_everywhere, put_owner_name, &
                            is_shared_adapter
  use c_calls, only: has_numbers_in_registers, find_wide_form, find_fast_form, is_fused_operation, &
               is_high_product, note_root, root, roots, &
      write_object_calls
  use a2_lines, only: a2_text
  use a2_output, only: declare_name
  use messages, only: reject, is_linked, is_extended, checks_bounds, checks_loops, checks_recursion, rule_bounds, rule_loops, &
                      rule_recursion
  use run_time_checks, only: is_checked_for, open_report, add_report, add_name, add_designator, &
                             add_marked_number, stop_with_numbers, stop_without_numbers
  use fortran_values, only: check_lengths, check_shapes, mark_shared_variables, divide_by_step
  use ir, only: type_bytes, operation, code_list, open_code, o_pure
  use fortran_values, only: n_rank_or_star, may_be_missing, may_be_empty, write_own_box, alternate_place
  use tree, only: node, nodes, e_named, e_name, e_literal, e_intrinsic, e_empty, e_section, e_implied_do, e_typed, &
                          e_parentheses, e_member, e_call, e_images, e_constructor, new_node, e_alternate, &
                          e_structure, e_binary, e_unary
  use symbols, only: intent_in, is_procedure_kind, symbol, symbols_used, types, scope, entry, find_outward, b_character, b_any, &
                     b_logical, b_real, l_deferred, b_integer, b_nothing, b_derived, s_variable, s_constant, a_assumed_size
  use intrinsics, only: i_lbound, i_move_alloc, intrinsic
  use constant_values, only: find_character, find_start, is_control, find_value, next_character, is_constant_expression
  use array_sizes, only: part, count_elements, same_values
  use expression_types, only: fit_text
  use references, only: is_procedure_value, has_attribute
  use tree, only: child_of_kind
  use rule_numbers, only: r_main_program, r_execution_part, r_module, r_module_subprogram_part, r_internal_subprogram_part, &
                          r_function_subprogram, r_subroutine_subprogram, r_separate_module_subprogram, r_block, &
                          r_if_stmt, r_if_construct, r_if_then_stmt, r_else_if_stmt, r_else_stmt, r_do_construct, &
                          r_end_do_stmt, r_case_construct, r_assignment_stmt, r_call_stmt, r_allocate_stmt, &
                          r_deallocate_stmt, r_return_stmt, r_stop_stmt, r_error_stop_stmt, r_cycle_stmt, r_exit_stmt, &
                          r_pause_stmt, &
                          r_case_stmt, r_case_value, r_continue_stmt, r_goto_stmt, r_computed_goto_stmt, r_assign_stmt, &
                          r_assigned_goto_stmt, r_arithmetic_if_stmt, r_format_stmt, r_pointer_assignment_stmt, &
                          r_nullify_stmt, r_where_stmt, r_where_construct, r_where_construct_stmt, &
                          r_masked_elsewhere_stmt, r_elsewhere_stmt, r_end_where_stmt, r_forall_stmt, &
                          r_forall_construct, r_end_forall_stmt, r_concurrent_header, r_concurrent_control, &
                          r_concurrent_locality, r_loop_control, r_associate_construct, r_association, &
                          r_block_construct, r_select_type_construct, r_select_rank_construct, r_type_guard_stmt, &
                          r_select_rank_case_stmt, r_selector, r_allocation, r_alloc_opt, r_dealloc_opt, &
                          r_sync_all_stmt, r_sync_images_stmt, r_sync_memory_stmt, r_sync_team_stmt, r_form_team_stmt, &
                          r_event_post_stmt, r_event_wait_stmt, r_event_wait_spec, r_until_spec, r_form_team_spec, &
                          r_lock_stmt, r_unlock_stmt, r_lock_stat, r_sync_stat, r_fail_image_stmt, &
                          r_coarray_association, r_change_team_construct, r_team_value, r_allocate_object, r_stop_code, &
                          r_data_stmt, &
                          r_data_stmt_object, r_data_stmt_value, r_critical_construct, r_print_stmt, r_write_stmt, &
                          r_read_stmt, r_open_stmt, r_close_stmt, r_inquire_stmt, r_backspace_stmt, r_endfile_stmt, &
                          r_rewind_stmt, r_flush_stmt, r_wait_stmt, r_entry_stmt, r_include_stmt, r_namelist_stmt, &
                          r_implicit_part, r_stmt_function_stmt, r_specification_part, r_equivalence_stmt
  use ir, only: o_fence, o_mark, o_release, o_end, o_procedure_address, t_none, t_i32, t_i64, t_i8, t_u64, &
                t_f32, t_f64, o_convert, &
                o_data, o_end_data, o_zeros, o_constant, &
                o_address, o_local, o_parameter, o_load, o_store, o_add, o_subtract, o_multiply, o_divide, o_and, o_one_rounding, &
                o_multiply_high, &
                o_or, o_xor, o_equal, o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal, o_call, o_call_address, &
                o_return, o_block, o_loop, o_if, o_else, o_label, o_jump, o_switch, o_case, o_copy_memory, add_operation
  use ir_writer, only: stands_elsewhere, code, local_top, depth, add, add_plain, add_number, open_procedure, close_procedure, &
                       reserve_local, load_local, set_local, change_local, open_block, close_block, branch, &
                       open_counted_loop, close_counted_loop
  use data_image, only: constants, open_image, write_image
  use shared_storage, only: find_groups, blocks, block_first
  use assembly_calls, only: open_assembly_calls, note_procedure
  use c_data, only: find_c_data, data_name, data_count
  use c_calls, only: wanted_name, wanted, given_name, given, open_c_calls, take_written_functions, note_export, &
                     note_pointer, exported, exports, is_called_by_c
  use fortran_layout, only: new_name, without_final
  use fortran_values, only: needed_mask
  use fortran_layout, only: lower_is_one, is_null, takes_addresses, c_name, is_kind_list, is_wide, write_message, &
                          lay_out_types, name_symbols, open_objects, bytes_of, ir_type, variable_bytes, &
                          parameter_count, passing_of, result_form, is_internal, has_start, write_start, put_variable, &
                          storage, group, groups, box_bytes, dimension_place, cobound_place, is_text, closure_bytes, d_address, &
                          d_version, d_rank, &
                          has_allocatable, d_length, d_lower, d_extent, d_stride, object, h_none, &
                          h_data, h_local, h_value, h_parameter, &
                          h_indirect, f_none, f_value, f_address, f_text, f_raw, f_raw_text
  use fortran_values, only: statement_record, open_statement, close_statement, close_inside, begin_unit, this_unit, &
                          open_box_field, add_box_end, &
                          link_place, write_value, write_as, write_condition, write_address, write_text, &
                          is_one_character, open_field, gives_pointer_array, &
                          write_home, write_box, write_box_address, widen_box, narrow_box, copy_outer_box, short_box_of, &
                          write_reference, write_call_of, &
                          write_closure, write_presence, write_element_bytes, write_table, write_dynamic_table, &
                          write_extension_test, store_text, store_value, store_start, store_pointer, free_box, &
                          run_ends, ends_place, uses_temporary, take_for_caller, open_bounds, write_bound, write_box_count, &
                          write_assignment, prepare_source, check_source, has_vector, save_changed_object, is_designator, &
                          store_temporary, temporary_is_own, is_temporary, end_parts_later, ends_later, free_array, r_free_parts, &
                          store_temporary, store_own_text, assign_masked, set_mask, &
                          open_address, open_value, load_box_field, add_offset, &
                          copy_local, clear, fail_if, take, convert, store_kind_of_box, prepare, prepare_all, forget, &
                          set_prepared, prepared_count, p_address, p_value, p_box, p_text, p_vectors, &
                index_place, nest_record, open_nest, &
                          open_extents, &
                          open_loops, close_nest, constant_length, local_length, request_type, r_table, n_element, n_free, &
                          table_template, table_start, object_address, write_new_object, interface_or, &
                          fill_intrinsic_slots, is_named, is_library_box, find_library, add_library_name, &
                          write_character, write_library_call, take_box, write_box_element, copy_class, &
                          copy_class_object, call_comparison, scale_length, character_type, n_assign, &
                          write_derived, n_form_team, n_change_team, n_end_team, n_team_status, n_number_status, &
                          write_text_address, write_length, n_stop, n_start, n_memory, n_new_memory, n_finish, n_end_text, &
                          n_make_result, n_announce_text, n_announce_number, n_pause_text, n_pause_number, n_thread_memory
  use fortran_values, only: is_scattered, store_scattered, open_array, write_array_start, write_size, n_allocate
  use fortran_types, only: write_requests
  use fortran_values, only: request, requests, r_adapter, r_entry, write_symbol_length
  use fortran_objects, only: store_declared_bounds, store_length, store_text_bytes, write_bytes_of_box, renew_components
  use a2_lines, only: is_library
  use used_procedures, only: leave_out_unused
  use stored_library, only: is_stored, add_stored_body
  use fortran_transfer, only: write_transfer_statement, open_transfer_output, transfer_label, transfer_status
  use fortran_variables, only: start_by_table
  use fortran_layout, only: is_value_type, is_box
  use fortran_variables, only: entry_result
  use fortran_variables, only: gather_arguments, scatter_arguments
  use fortran_variables, only: is_result_of_entry, find_entry_results, load_parameter, open_arguments, open_needed, &
                          open_raw_array, open_variables, open_local, free_variable, &
                          open_new_box, free_variables, free_privates, open_first_element, &
                            group_unit, &
                          this_procedure, entry_results
  use directive_constructs, only: clause_of, d_parallel, d_do, d_sections, d_section, d_single, d_master, d_critical, &
                          d_atomic, d_ordered, d_workshare, d_loop, d_scope, d_barrier, d_flush, k_threads, k_if, k_ordered, &
                          k_nowait, k_filter, k_depend, k_linear, k_grain, k_tasks, k_at, k_severity, k_message, &
                          d_error, d_task, d_taskloop, d_target, d_teams, d_distribute, k_final, k_limit, k_detach, &
                          d_other, k_placement, k_allocators, d_simd, k_read, k_write, k_word
  use directive_meaning, only: f_copyin, f_copyprivate, f_first, f_last, f_reduction, f_linear
  use directive_output, only: open_threads, open_own, open_alias, call_threads, write_region_closure, loop_nest, find_loop, &
                          open_shares, close_shares, open_parts, open_iterations, close_iterations, close_parts, n_run_rounds, &
                          n_begin_rounds, n_begin_turn, n_end_turn, set_loop_variables, set_last_variables, &
                          write_first_of_all, is_within, &
                          n_set_team, n_is_first_team, n_enter_task, n_leave_task, n_report_error, n_share_task, &
                          begin_teams, last_part, &
                          has_both, write_iteration_of, begin_shares, schedule_kind, linear_limit, &
                          is_loop_variable, n_barrier, n_keep_order, n_end_loop, &
                          n_begin_iteration, n_end_iteration, n_begin_ordered, n_end_ordered, n_post, n_wait_for, &
                          n_begin_single, n_offer, n_offered, n_begin_critical, n_end_critical, n_begin_exclusive, &
                          n_end_exclusive, n_run_team, n_thread_number
  use fortran_values, only: find_modes, open_modes, close_modes, open_kept, keeps_order, n_exchange_if, n_exchange_long_if, &
                            has_free_sum
  use loops_on_threads, only: find_shared_loop, own, owns, work
  use fortran_values, only: write_frame_place, write_first_copy, find_regions, set_link, has_region, write_as, writes_first_values
  use fortran_values, only: n_construct_allocator, n_end_allocator, note_placed
  use fortran_values, only: open_placement, n_place_box, save_subscripts, is_packed, store_packed, pack_closure, &
    write_component_address
  use rule_numbers, only: r_directive_construct, r_directive_private, r_directive_clause, r_directive_declaration_stmt
  use symbols, only: unit_scope
  use fortran_layout, only: write_spelling, check_format_statement
  implicit none
  private
  public :: write_program, has_main, first_values
  logical, allocatable :: is_group_elsewhere(:)
  integer, parameter :: short_limit = 400            ! tokens of a procedure from another file that is read in place of its call
  integer :: first_values = 0                        ! procedure that calculates them in an object file of its own, 0: none

  ! Open constructs that exit and cycle can leave. A block with variables gives back their memory
  integer, parameter :: loop_limit = 200
  integer :: simd_directive = 0                      ! that the present statement is in, 0: none
  integer :: placements = 0, placement(20)           ! clauses of directives allocate that wait for their statement
  integer :: loops
  integer :: loop_name(loop_limit), loop_exit(loop_limit), &
             loop_cycle(loop_limit)    ! depth of the block. cycle: 0 if it is no loop
  integer :: loop_first(loop_limit)                  ! its first statement
  integer(int64) :: loop_ends(loop_limit)            ! see ends_place
  integer :: loop_scope(loop_limit)                  ! 0: no variables

  integer, parameter :: case_limit = 4000, range_limit = 256     ! a longer range is compared, not listed
  integer(int64) :: case_number(case_limit)          ! of all open select case constructs, each in the order of the numbers
  integer :: case_label(case_limit), cases

  integer :: labels                                  ! so far
  integer :: number_of(99999), unit_with(99999)      ! of a label of the program: in the output, the procedure that has it
  integer :: units
  integer, allocatable :: late(:)                    ! saved variables whose first value has to be calculated
  integer :: lates

  logical :: has_main                                ! otherwise it is a library for C
  logical :: has_transfer                            ! the program reads or writes
  integer :: w_stat, w_team, w_team_number, w_source, w_mold, w_errmsg, w_class, w_reduce, w_default

  integer :: image_status(1000), image_statuses = 0  ! variables in x[1, stat=s] whose statement has not been written
  integer :: image_team(1000)                        ! what stands behind team= or team_number= there, 0: nothing
  logical :: is_team_number(1000)

  ! Parallel constructs become procedures behind the one that they stand in, and the threads call them
  integer, parameter :: region_limit = 1000
  integer :: written_part = 0                        ! the program unit or parallel construct whose procedure is written
  integer :: region_node(region_limit), region_name(region_limit), region_outer(region_limit), regions
  integer :: region_shared(region_limit)             ! control of do concurrent that the threads share, 0: another construct
  integer(int64) :: region_limits(region_limit), region_amount(region_limit)     ! places: limits of its loops, operations
  logical :: is_in_rounds = .false.                  ! of a do concurrent around the statement, which has the threads
  type(object_record) :: kept_object(100)            ! of scalars of which each thread has its own one
  type(loop_nest) :: ordered_nest                    ! of the present loop, for depend (sink)

  integer, parameter :: forall_limit = 700
  integer(int64), parameter :: long_loop = 16        ! rounds of a loop in DATA with the same value that become a loop
  type :: forall_record                              ! foralls inside each other
    integer :: levels
    integer :: header(forall_limit)
    integer(int64) :: rest(14000), step(14000)       ! 20 for each
    integer(int64) :: masks(forall_limit)            ! place of the address of the kept masks, -1: none
    integer :: kept_at(forall_limit)                 ! the level whose statements have the masks
    integer(int64) :: cursor(forall_limit)           ! place of the address of the next one
    integer(int64) :: limits(forall_limit)           ! the same for the limits: the first value, the step and the number of rounds
    integer(int64) :: limits_cursor(forall_limit)
    integer :: before                                ! how many values are prepared in front of the loops
  end type forall_record

  integer, parameter :: most_late = 4
  integer :: late_count, late_object(most_late), late_node(most_late)         ! see find_late
  integer :: return_depth                            ! the block that return leaves
  integer :: first_entry, entry_label                ! where the procedure begins, 0: at its beginning

  integer, allocatable :: running(:)                 ! by procedure: data that are 1 while it runs, 0: none

  type(code_list) :: body                            ! from the library

contains

  subroutine write_program(program)
    integer, intent(in) :: program
    integer :: n
    call enter_text(spelling, 'stat', w_stat)
    call enter_text(spelling, 'team', w_team)
    call enter_text(spelling, 'team_number', w_team_number)
    call enter_text(spelling, 'source', w_source)
    call enter_text(spelling, 'mold', w_mold)
    call enter_text(spelling, 'errmsg', w_errmsg)
    call enter_text(spelling, 'class', w_class)
    call enter_text(spelling, 'reduce', w_reduce)
    call enter_text(spelling, 'default', w_default)
    call refuse_unsupported()
    do n = 1, nodes
      if (node(n)%kind == r_format_stmt .and. node(n)%child > 0) call check_format_statement((node(node(n)%child)%token))
    end do
    call leave_out_images()
    call lay_out_types()
    call find_groups(program)
    call name_symbols()
    if (makes_objects) call name_groups()
    call open_objects()
    call find_regions()
    call find_modes()
    call open_threads()
    call open_assembly_calls()
    call open_c_calls()
    call open_transfer_output()
    labels = 0
    cases = 0
    units = 0
    do n = 1, 99999
      unit_with(n) = 0
    end do
    has_main = .false.
    has_transfer = .false.
    do n = 1, nodes
      if (is_transfer(node(n)%kind)) has_transfer = .true.
    end do
    call write_data()
    n = node(program)%child
    do while (n > 0)
      call write_unit(n, program)
      n = node(n)%next
    end do
    if (makes_objects .and. .not. keeps_file_calls) call write_called_elsewhere(program)
    if (.not. is_library) call add_called_bodies()
    do n = 1, image_statuses
      if (image_status(n) > 0) call reject(node(image_status(n))%token, 'stat of an image not supported here')
    end do
    if (makes_objects) then
      call write_calculation(program)
    else if (.not. is_library .and. .not. has_main) then
      call write_library_start(program)
    end if
    call write_requests()
    call mark_shared_variables()
    if (is_library) return
    if (makes_objects) then
      call finish_object()
      return
    end if
    data_count = 0
    if (is_linked) call find_c_data(wanted_name, wanted, given_name, given)
    call leave_out_unused(code, constants, spelling%count, n_start, exported, exports, data_name, data_count)
    call add_operation(constants, o_data, t_none, n_memory, 8_int64)       ! for library/memory.a2
    call add_operation(constants, o_zeros, t_none, 0, 1280_int64)      ! and behind 512 bytes for thread_memory
    call add_operation(constants, o_end_data, t_none, 0, 0_int64)
  end subroutine write_program

  ! An object file of its own has everything that other files can use, and the library stays outside
  subroutine finish_object()
    integer :: i, start
    data_count = 0
    call find_c_data(wanted_name, wanted, given_name, 0)
    if (first_values > 0) call note_root(first_values)
    start = 0
    if (has_main) start = n_start
    if (roots == 0) call note_root(n_start)
    call leave_out_unused(code, constants, spelling%count, n_start, root, roots, data_name, data_count)
    do i = 1, requests
      if (request(i)%kind == r_adapter) then
        if (is_shared_adapter(request(i)%subject)) call declare_name('.weak ', spelling, request(i)%name)
        cycle
      end if
      if (request(i)%kind == r_entry) cycle
      if (is_same_everywhere(request(i)%subject)) call declare_name('.weak ', spelling, request(i)%name)
    end do
    call write_object_calls(a2_text, start, first_values)
  end subroutine finish_object

  subroutine name_groups()                           ! equivalence in a module: by the first variable
    integer :: s, g, b
    logical, allocatable :: is_named(:)
    allocate (is_group_elsewhere(group_limit), is_named(group_limit))
    do g = 1, groups
      is_group_elsewhere(g) = .false.
      is_named(g) = .false.
    end do
    do b = 1, blocks                                 ! these have a name for C
      is_named(storage(block_first(b))%group) = .true.
    end do
    do s = 1, symbols_used
      g = storage(s)%group
      if (g == 0) cycle
      if (is_named(g) .or. .not. is_in_module(s)) cycle
      is_named(g) = .true.
      call put_owner_name(s, '..memory', group(g)%name)
      is_group_elsewhere(g) = is_elsewhere(s)
      if (is_elsewhere(s) .or. .not. group(g)%is_saved) cycle
      call note_root(group(g)%name)
      call declare_name('.global ', spelling, group(g)%name)
    end do
  end subroutine name_groups

  subroutine write_calculation(program)
    integer, intent(in) :: program
    integer :: n
    logical :: is_needed
    is_needed = lates > 0
    do n = 1, nodes
      if (node(n)%kind /= r_data_stmt) cycle
      if (.not. is_text_elsewhere(n)) is_needed = .true.
    end do
    if (.not. is_needed) return
    call enter_text(spelling, 'ffc_calculate', first_values)
    call begin_unit(0)
    call open_procedure(first_values)
    writes_first_values = .true.
    call calculate_data()
    call run_data_statements(program)
    writes_first_values = .false.
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_calculation

  subroutine refuse_unsupported()                    ! what would otherwise give wrong results without a message
    integer :: n, s
    do n = 1, nodes
      if (node(n)%kind == r_directive_private .or. node(n)%kind == e_empty .or. node(n)%kind == 0) cycle      ! no type there
      call refuse_kind(node(n)%type, node(n)%token)
    end do
    do s = 1, symbols_used
      call refuse_kind(symbol(s)%type, symbol(s)%token)
    end do
  end subroutine refuse_unsupported

  subroutine leave_out_images()                      ! a program has one image, so a[1] is a
    integer :: n, a, next, team
    logical :: has_number
    do n = 1, nodes
      if (node(n)%kind /= e_images) cycle
      a = node(n)%child
      if (a == 0) cycle
      if (last_is_star(a)) cycle                     ! allocate (a[2:*])
      next = node(a)%next
      team = 0
      has_number = .false.
      do while (next > 0)
        if (node(next)%kind == e_named) then
          if (token(node(next)%token)%value == w_team .or. token(node(next)%token)%value == w_team_number) then
            team = node(next)%child
            has_number = token(node(next)%token)%value == w_team_number
          end if
        end if
        next = node(next)%next
      end do
      next = node(a)%next
      do while (next > 0)
        if (node(next)%kind == e_named) then
          if (token(node(next)%token)%value == w_stat) then
            if (image_statuses == size(image_status)) call reject(node(next)%token, 'too many stat= of images')
            image_statuses = image_statuses + 1
            image_status(image_statuses) = node(next)%child
            image_team(image_statuses) = team
            is_team_number(image_statuses) = has_number
          end if
        end if
        next = node(next)%next
      end do
      next = node(n)%next
      node(n) = node(a)
      node(n)%next = next
    end do
  end subroutine leave_out_images

  function last_is_star(first) result(answer)        ! [2:*] or [*]
    integer, intent(in) :: first
    logical :: answer
    integer :: n
    n = first
    do while (node(n)%next > 0)
      n = node(n)%next
    end do
    if (node(n)%kind == e_section) n = part(n, 2)
    answer = n > 0
    if (answer) answer = node(n)%kind == e_alternate
  end function last_is_star

  subroutine clear_image_statuses(n)                 ! x[1, stat=s] in the statement n
    integer, intent(in) :: n
    integer :: i, t
    do i = 1, image_statuses
      if (image_status(i) == 0) cycle
      t = node(image_status(i))%token
      if (t < node(n)%token .or. t >= node(n)%behind) cycle
      if (image_team(i) == 0) then
        call set_status(image_status(i))
      else
        call set_team_status(image_status(i), image_team(i), is_team_number(i))
      end if
      image_status(i) = 0
    end do
  end subroutine clear_image_statuses

  subroutine refuse_kind(type, t)
    integer, intent(in) :: type, t
    if (type <= 0 .or. t == 0) return
    if (types(type)%kind > 16) call reject(t, 'kind not supported here')
  end subroutine refuse_kind

  function is_transfer(kind) result(answer)
    integer, intent(in) :: kind
    logical :: answer
    select case (kind)
    case (r_print_stmt, r_write_stmt, r_read_stmt, r_open_stmt, r_close_stmt, r_inquire_stmt, r_backspace_stmt, r_endfile_stmt, &
          r_rewind_stmt, r_flush_stmt, r_wait_stmt)
      answer = .true.
    case default
      answer = .false.
    end select
  end function is_transfer

  subroutine write_data()                            ! saved variables and constants
    integer :: s
    logical :: is_complete
    lates = 0
    allocate (late(symbols_used))
    do s = 1, groups
      group_unit(s) = 0
    end do
    do s = 1, symbols_used
      if (.not. is_data(s)) cycle
      object(s)%home = h_data
      object(s)%place = symbol(s)%place
      if (is_stored(int(symbol(s)%place))) cycle
      if (is_elsewhere(s) .and. symbol(s)%kind == s_variable .and. storage(s)%group == 0) cycle
      if (storage(s)%group > 0) then
        object(s)%place = group(storage(s)%group)%name
        object(s)%offset = storage(s)%offset
        cycle
      end if
      if (symbol(s)%kind == s_constant .and. symbol(s)%rank > 0 .and. symbol(s)%elements < 0) &
        call reject(symbol(s)%token, 'the number of elements of this constant is not known here')
      if (makes_objects .and. symbol(s)%kind == s_variable) then
        if (is_in_module(s)) then
          call note_root(int(symbol(s)%place))
          call declare_name('.global ', spelling, int(symbol(s)%place))
        end if
      end if
      call write_start(s, is_complete)
      if (is_complete) cycle
      if (is_library) call reject(symbol(s)%token, 'has to be constant in a library')
      lates = lates + 1
      late(lates) = s
    end do
    call write_groups()
    call sort_late_values()
  end subroutine write_data

  subroutine sort_late_values()                      ! a constant comes behind those that its value needs
    integer, allocatable :: found(:)
    logical, allocatable :: waits(:)
    integer :: i, count
    if (lates < 2) return
    allocate (found(lates), waits(symbols_used))
    do i = 1, symbols_used
      waits(i) = .false.
    end do
    do i = 1, lates
      waits(late(i)) = .true.
    end do
    count = 0
    do i = 1, lates
      call add_late(late(i), waits, found, count)
    end do
    do i = 1, lates
      late(i) = found(i)
    end do
  end subroutine sort_late_values

  recursive subroutine add_late(s, waits, found, count)
    integer, intent(in) :: s
    logical, intent(inout) :: waits(:)
    integer, intent(inout) :: found(:), count
    if (.not. waits(s)) return
    waits(s) = .false.
    call add_constants_in(symbol(s)%start, waits, found, count)
    count = count + 1
    found(count) = s
  end subroutine add_late

  recursive subroutine add_constants_in(n, waits, found, count)
    integer, intent(in) :: n
    logical, intent(inout) :: waits(:)
    integer, intent(inout) :: found(:), count
    integer :: a
    if (n == 0) return
    if (node(n)%kind == e_name .and. node(n)%symbol > 0) then
      if (symbol(node(n)%symbol)%kind == s_constant) call add_late(node(n)%symbol, waits, found, count)
    end if
    a = node(n)%child
    do while (a > 0)
      call add_constants_in(a, waits, found, count)
      a = node(a)%next
    end do
  end subroutine add_constants_in

  subroutine write_groups()                          ! data of variables that share memory
    integer :: g, s
    logical :: is_complete
    do g = 1, groups
      if (.not. group(g)%is_saved) cycle
      if (allocated(is_group_elsewhere)) then
        if (is_group_elsewhere(g)) cycle
      end if
      call open_image()
      do s = 1, symbols_used
        if (storage(s)%group /= g) cycle
        if (.not. is_data(s)) cycle
        is_complete = .true.
        call put_variable(int(storage(s)%offset), s, symbol(s)%start, is_complete)
        if (is_complete) cycle
        lates = lates + 1
        late(lates) = s
      end do
      call write_image(group(g)%name, group(g)%behind - group(g)%first, 8)
    end do
  end subroutine write_groups

  function is_data(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (symbol(s)%token == 0 .and. .not. is_kind_list(s) .or. symbol(s)%argument > 0 .or. symbol(s)%place == 0) return
    answer = symbol(s)%kind == s_variable .and. symbol(s)%is_saved .or. symbol(s)%kind == s_constant .and. .not. symbol(s)%is_known
  end function is_data

  recursive subroutine write_unit(n, program)
    integer, intent(in) :: n, program
    if (is_text_elsewhere(n)) then
      if (node(n)%kind == r_module) call write_instances(child_of_kind(n, r_module_subprogram_part), program)
      return
    end if
    if (node(n)%kind == r_main_program) has_main = .true.
    if (node(n)%kind == r_main_program) call write_procedure(n, n_start, program, 0)
    if (node(n)%kind == r_function_subprogram .or. node(n)%kind == r_subroutine_subprogram .or. &
        node(n)%kind == r_separate_module_subprogram) &
      call write_all_entries(n)
    call write_inner(n, program)
  end subroutine write_unit

  recursive subroutine write_instances(part, program)           ! of the templates in a module of another file
    integer, intent(in) :: part, program
    integer :: child
    if (part == 0) return
    child = node(part)%child
    do while (child > 0)
      if (node(child)%kind == r_function_subprogram .or. node(child)%kind == r_subroutine_subprogram) then
        if (.not. is_text_elsewhere(child)) call write_unit(child, program)
      end if
      child = node(child)%next
    end do
  end subroutine write_instances

  ! Short procedures of modules in other object files: the optimiser reads them in place of their calls and writes no code for them.
  ! Those that nothing here calls are not translated
  subroutine write_called_elsewhere(program)
    integer, intent(in) :: program
    integer, allocatable :: body(:)                  ! by name: the procedure, 0: none or already written
    logical, allocatable :: is_module_data(:)        ! by name: a variable or a group of them
    integer :: n, part, child, name, i
    allocate (body(spelling%count), is_module_data(spelling%count))
    do i = 1, size(body)
      body(i) = 0
      is_module_data(i) = .false.
    end do
    do i = 1, symbols_used
      if (symbol(i)%kind /= s_variable .or. object(i)%home /= h_data) cycle
      if (is_in_module(i)) is_module_data(int(object(i)%place)) = .true.
    end do
    n = node(program)%child
    do while (n > 0)
      part = 0
      if (node(n)%kind == r_module) then
        if (is_text_elsewhere(n)) part = child_of_kind(n, r_module_subprogram_part)
      end if
      child = 0
      if (part > 0) child = node(part)%child
      do while (child > 0)
        if (is_short_body(child) .and. is_text_elsewhere(child)) body(int(symbol(node(child)%symbol)%place)) = child
        child = node(child)%next
      end do
      n = node(n)%next
    end do
    i = 0
    do while (i < code%count)                        ! the bodies written here can call others
      i = i + 1
      if (code%op(i)%code /= o_call) cycle
      name = code%op(i)%a
      if (name > size(body)) cycle
      if (body(name) == 0) cycle
      call write_elsewhere((body(name)), is_module_data)
      body(name) = 0
    end do
  end subroutine write_called_elsewhere

  subroutine add_called_bodies()                     ! the same for the runtime library
    integer :: i, first
    if (is_linked) call take_written_functions()        ! those stay calls
    call open_code(body)
    if (default_integer /= 4 .or. default_real /= 4 .or. default_double /= 8) return         ! its results have the usual kinds
    i = 0
    do while (i < code%count)
      i = i + 1
      if (code%op(i)%code /= o_call .and. (code%op(i)%code < o_mark .or. code%op(i)%code > o_release)) cycle
      first = code%count + 1
      call add_stored_body(code, code%op(i)%a)
      if (is_linked .and. code%count >= first) call mark_pure_functions(first)
    end do
  end subroutine add_called_bodies

  subroutine mark_pure_functions(first)              ! in the body of the library that begins at first
    integer, intent(in) :: first
    type(operation) :: op
    integer :: i, single, name, lanes, called, form, meaning
    logical :: is_for_rare                           ! this body calls the exact function
    body%count = 0
    do i = first, code%count
      op = code%op(i)
      call add_operation(body, op%code, op%type, op%a, op%n)
    end do
    code%count = first - 1
    call find_fast_form((body%op(1)%a), called, form, meaning)
    is_for_rare = meaning == -3
    do i = 1, body%count
      op = body%op(i)
      if (op%code == o_call .and. is_fused_operation((op%a))) then
        call add_operation(code, o_multiply, op%type, 0, 0_int64)
        call add_operation(code, o_one_rounding, t_none, 0, 0_int64)
        op%code = o_add
        op%a = 0
        op%n = 0
      else if (op%code == o_call .and. is_high_product((op%a))) then
        op%code = o_multiply_high
        op%a = 0
        op%n = 0
      else if (op%code == o_call) then
        call find_wide_form(op%a, single, name, lanes)
        call find_fast_form(op%a, called, form, meaning)
        if (is_for_rare) called = op%a
        if (form > 0) call add_operation(code, o_pure, t_none, form, int(meaning, int64))
        if (single > 0) call add_operation(code, o_pure, t_none, single, 1_int64)
        if (name > 0) call add_operation(code, o_pure, t_none, name, int(lanes, int64))
        op%a = called
      end if
      call add_operation(code, op%code, op%type, op%a, op%n)
    end do
  end subroutine mark_pure_functions

  function is_short_body(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= r_function_subprogram .and. node(n)%kind /= r_subroutine_subprogram) return
    if (node(n)%behind - node(n)%token > short_limit) return
    answer = child_of_kind(n, r_internal_subprogram_part) == 0
  end function is_short_body

  ! It may use variables of modules, but no constants in memory larger than a number, because those would stand here once more
  subroutine write_elsewhere(n, is_module_data)
    integer, intent(in) :: n
    logical, intent(in) :: is_module_data(:)         ! by name
    integer :: before, name, i
    before = code%count
    stands_elsewhere = .true.
    call write_procedure(n, int(symbol(node(n)%symbol)%place), 0, 0)
    stands_elsewhere = .false.
    do i = before + 1, code%count
      if (code%op(i)%code /= o_address .and. code%op(i)%code /= o_procedure_address) cycle
      if (code%op(i + 1)%code == o_load) cycle
      name = code%op(i)%a
      if (name <= size(is_module_data)) then
        if (is_module_data(name)) cycle
      end if
      code%count = before
      return
    end do
  end subroutine write_elsewhere

  function is_text_elsewhere(n) result(answer)       ! in the source of a module of another object file, whose submodule this is
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (makes_objects .and. node(n)%token > 0) answer = is_checked_for(node(n)%token, rule_elsewhere)
    if (node(n)%kind == r_internal_subprogram_part) answer = .false.         ! its procedures decide
    if (.not. answer) return
    if (node(n)%kind /= r_function_subprogram .and. node(n)%kind /= r_subroutine_subprogram) return
    if (node(n)%symbol > 0) answer = .not. is_in_instance(node(n)%symbol)
  end function is_text_elsewhere

  recursive subroutine write_inner(n, program)       ! the procedures in a unit
    integer, intent(in) :: n, program
    integer :: child
    if (node(n)%kind == r_main_program .or. node(n)%kind == r_function_subprogram .or. node(n)%kind == &
        r_subroutine_subprogram .or. &
        node(n)%kind == r_separate_module_subprogram) call write_statement_functions(n)
    child = node(n)%child
    do while (child > 0)
      select case (node(child)%kind)
      case (r_module_subprogram_part, r_internal_subprogram_part, r_function_subprogram, r_subroutine_subprogram, &
            r_separate_module_subprogram)
        call write_unit(child, program)
      end select
      child = node(child)%next
    end do
  end subroutine write_inner

  ! ------ Procedures

  function has_statement_function(n) result(answer)  ! in its declarations
    integer, intent(in) :: n
    logical :: answer
    integer :: part, f
    answer = .false.
    part = child_of_kind(n, r_specification_part)
    if (part == 0) return
    f = node(part)%child
    do while (f > 0)
      if (node(f)%kind == r_stmt_function_stmt .and. node(f)%symbol > 0) answer = .true.
      f = node(f)%next
    end do
  end function has_statement_function

  subroutine write_statement_functions(n)            ! f(x) = x + 1 in the declarations of n: like an internal function
    integer, intent(in) :: n
    integer :: part, f, s, value, form
    integer(int64) :: place
    type(statement_record) :: statement
    part = child_of_kind(n, r_specification_part)
    if (part == 0) return
    f = node(part)%child
    do while (f > 0)
      if (node(f)%kind == r_stmt_function_stmt .and. node(f)%symbol > 0) then
        s = node(f)%symbol
        value = node(f)%last
        call open_procedure(int(symbol(s)%place))
        call begin_unit(symbol(s)%inner)
        units = units + 1
        this_procedure = s
        form = result_form(s)
        call place_arguments(s, form, .false.)
        if (form == f_box) then                      ! a text, whose memory lives until the statement with the call ends
          if (types(symbol(s)%type)%length < 0) call reject(node(f)%token, 'statement function not supported here')
          call open_statement(statement)
          call open_address(place)
          call add(o_constant, t_i64, 0, bytes_of(symbol(s)%type))
          call take_for_caller()
          call add_plain(o_store, t_u64)
          call close_kept(statement)
        end if
        call open_statement(statement)
        if (form == f_value) then
          call open_value(place, ir_type(symbol(s)%type))
          call write_as(value, ir_type(symbol(s)%type))
          call add_plain(o_store, ir_type(symbol(s)%type))
          call close_statement(statement)
          call load_local(place, ir_type(symbol(s)%type))
          call add_plain(o_return, ir_type(symbol(s)%type))
        else
          if (form /= f_box) then
            call open_address(place)
            call load_parameter(0_int64)
            call add_plain(o_store, t_u64)
          end if
          call store_value(place, symbol(s)%type, constant_length(symbol(s)%type), value, .true.)
          if (form == f_box) then
            call load_parameter(0_int64)
            call load_local(place, t_u64)
            call add_plain(o_store, t_u64)
          end if
          call close_statement(statement)
          call add_plain(o_return, t_none)
        end if
        call close_procedure()
      end if
      f = node(f)%next
    end do
  end subroutine write_statement_functions

  ! A procedure with entry statements is written once for each of them. Each begins with a jump to its place
  recursive subroutine write_all_entries(n)
    integer, intent(in) :: n
    integer :: part
    call write_procedure(n, int(symbol(node(n)%symbol)%place), 0, 0)
    part = node(n)%child
    do while (part > 0)
      if (node(part)%kind == r_specification_part .or. node(part)%kind == r_execution_part) &
        call write_entries(part, n)
      part = node(part)%next
    end do
  end subroutine write_all_entries

  recursive subroutine write_entries(part, n)
    integer, intent(in) :: part, n
    integer :: child, base, s
    base = node(n)%symbol
    child = node(part)%child
    do while (child > 0)
      if (node(child)%kind == r_implicit_part) call write_entries(child, n)
      if (node(child)%kind == r_entry_stmt) then
        s = node(child)%symbol
        if (symbol(base)%result > 0 .and. symbol(s)%result /= symbol(base)%result) then
          if (max(result_form(s), result_form(base)) > f_address .and. result_form(s) /= result_form(base) .or. &
              symbol(symbol(s)%result)%is_allocatable .neqv. symbol(symbol(base)%result)%is_allocatable) &
            call reject(node(child)%token, 'entry with this result not supported here')
        end if
        call write_inner(n, 0)
        call rename_inner((symbol(base)%inner))
        call write_procedure(n, int(symbol(s)%place), 0, child)
      end if
      child = node(child)%next
    end do
  end subroutine write_entries

  ! The variables of the host have other places behind each entry, so that its internal procedures are written again
  subroutine rename_inner(host)
    integer, intent(in) :: host                      ! scope
    integer :: e, s, name
    e = scope(host)%first
    do while (e > 0)
      s = entry(e)%symbol
      e = entry(e)%next
      if (.not. is_procedure_kind(s) .or. symbol(s)%scope /= host) cycle
      if (symbol(s)%is_external .or. symbol(s)%argument > 0) cycle
      call new_name(name)
      symbol(s)%place = name
    end do
  end subroutine rename_inner

  recursive subroutine place_entry(n)                          ! between the declarations: in front of the first statement
    integer, intent(in) :: n
    integer :: child
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == r_implicit_part) call place_entry(child)
      if (child == first_entry) call add(o_label, t_none, entry_label, 0_int64)
      child = node(child)%next
    end do
  end subroutine place_entry

  subroutine place_missing_arguments(base, s)        ! those that only other entries of the procedure have
    integer, intent(in) :: base, s
    call place_missing(base, s, .false.)
    call place_missing(base, s, .true.)
  end subroutine place_missing_arguments

  subroutine place_missing(base, s, opens_arrays)    ! the arrays last: their bounds can be missing arguments, too
    integer, intent(in) :: base, s
    logical, intent(in) :: opens_arrays
    integer :: e, d, i, k, way
    integer(int64) :: zero
    logical :: is_given
    type(statement_record) :: statement
    e = scope(symbol(base)%inner)%first
    do while (e > 0)
      d = entry(e)%symbol
      e = entry(e)%next
      if (symbol(d)%argument == 0) cycle
      is_given = .false.
      i = scope(symbol(s)%inner)%first
      do k = 1, symbol(s)%arguments                  ! the first names of a procedure
        if (entry(i)%symbol == d) is_given = .true.
        i = entry(i)%next
      end do
      if (is_given) cycle
      way = passing_of(d, .not. takes_addresses(base))
      if (opens_arrays) then
        if (way /= f_raw .and. way /= f_raw_text) cycle
        call add(o_constant, t_i32, 0, 0_int64)      ! never: the bounds can need other arguments
        call open_block(o_if)
        call open_statement(statement)
        call open_raw_array(d)
        call close_kept(statement)
        call close_block()
        cycle
      end if
      object(d)%is_open = .true.
      call reserve_local(16_int64, 8, zero)
      call clear(zero, 16_int64)
      object(d)%unit = this_unit
      object(d)%length = -1
      if (way == f_text .or. way == f_raw_text) object(d)%length = zero + 8
      object(d)%lower = -1
      object(d)%home = h_indirect
      if (way == f_value) object(d)%home = h_local
      object(d)%place = zero
    end do
  end subroutine place_missing

  subroutine share_results(base, s)                  ! the results of all entries have the same memory
    integer, intent(in) :: base, s
    integer :: e, r, own
    own = symbol(s)%result
    if (own == 0) return
    object(own)%shares = 0
    e = scope(symbol(base)%inner)%first
    do while (e > 0)
      r = entry(e)%symbol
      if (r /= own .and. is_result_of_entry(r)) then
        object(own)%is_alias = .true.
        object(r) = object(own)
        object(r)%shares = own
      end if
      e = entry(e)%next
    end do
  end subroutine share_results

  subroutine begin_run(s, n)                         ! of a procedure that is not recursive
    integer, intent(in) :: s, n
    integer :: i
    if (.not. allocated(running)) then
      allocate (running(symbols_used))
      do i = 1, symbols_used
        running(i) = 0
      end do
    end if
    if (running(s) == 0) then
      call new_name(running(s))
      call open_image()
      call write_image(running(s), 4_int64, 4)
    end if
    call add(o_address, t_none, running(s), 0_int64)
    call add_plain(o_load, t_i32)
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report('Recursive call to nonrecursive procedure ''')
    call add_name(symbol(s)%name)
    call add_report('''')
    call stop_without_numbers()
    call close_block()
    call add(o_address, t_none, running(s), 0_int64)
    call add(o_constant, t_i32, 0, 1_int64)
    call add_plain(o_store, t_i32)
  end subroutine begin_run

  subroutine write_procedure(n, name, program, entry_node)       ! program: 0 if this is not the main one. entry_node: 0 for the
    integer, intent(in) :: n, name, program, entry_node          ! procedure itself
    integer :: s, base, child, form
    logical :: has_inner, is_checked
    type(statement_record) :: before
    base = node(n)%symbol
    s = base
    if (entry_node > 0) s = node(entry_node)%symbol
    written_part = n
    entry_results = 0
    if (program == 0) call find_entry_results(n)
    first_entry = entry_node
    if (entry_node > 0) then
      labels = labels + 1
      entry_label = labels
    end if
    call open_procedure(name)
    if (has_numbers_in_registers(name)) call add_operation(code, o_pure, t_none, name, -5_int64)
    if (.not. stands_elsewhere) call note_procedure(s)
    if (is_linked .and. s > 0 .and. .not. stands_elsewhere) then
      if (c_name(s) /= 0) call note_export(s)
      if (c_name(s) == 0) then
        if (is_called_by_c(s)) call note_export(s)
      end if
    end if
    if (makes_objects .and. s > 0 .and. .not. stands_elsewhere) then
      if (is_in_module(s) .and. .not. is_internal(s)) then
        call note_root(name)
        call declare_name('.global ', spelling, name)
      end if
    end if
    call begin_unit(symbol(base)%inner)
    units = units + 1
    this_procedure = s
    if (program > 0) this_procedure = 0
    if (program > 0 .and. .not. makes_objects) then
      writes_first_values = .true.
      call calculate_data()
      call run_data_statements(program)
      writes_first_values = .false.
    end if
    loops = 0
    has_inner = child_of_kind(n, r_internal_subprogram_part) > 0 .or. has_statement_function(n) .or. &
                has_region(symbol(base)%inner)
    regions = 0
    form = f_none
    if (program == 0) form = result_form(s)
    child = scope(symbol(base)%inner)%first
    do while (child > 0)
      object(entry(child)%symbol)%is_open = .false.
      object(entry(child)%symbol)%length = -1        ! it can be the one behind another entry
      if (storage(entry(child)%symbol)%group > 0) group_unit(storage(entry(child)%symbol)%group) = 0
      child = entry(child)%next
    end do
    if (program == 0) call place_arguments(s, form, has_inner)
    if (program == 0) call place_missing_arguments(base, s)
    if (program == 0) call gather_arguments(s, before)
    if (form /= f_none) call open_result(s, symbol(s)%result, form, has_inner)
    if (program == 0) call open_arguments(s)
    late_count = 0
    if (program == 0 .and. entry_node == 0 .and. entry_results == 0 .and. .not. has_inner) call find_late(n)
    call open_variables(symbol(base)%inner)
    if (entry_results > 0) call share_results(base, s)
    is_checked = checks_recursion .and. program == 0
    if (is_checked) is_checked = is_checked_for(node(n)%token, rule_recursion) .and. .not. symbol(base)%is_recursive
    if (is_checked) call begin_run(base, n)
    call open_modes(n, program > 0)
    if (program > 0) call keep_first_piece()
    call open_block(o_block)
    return_depth = depth
    if (entry_node > 0) call add(o_jump, t_none, entry_label, 0_int64)
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == r_specification_part) call place_entry(child)
      if (node(child)%kind == r_execution_part .and. late_count == 0) call write_statements(child)
      if (node(child)%kind == r_execution_part .and. late_count > 0) call write_with_late(child, symbol(base)%inner)
      child = node(child)%next
    end do
    call write_label(node(n)%last)
    call close_block()
    if (is_checked) then
      call add(o_address, t_none, running(base), 0_int64)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_store, t_i32)
    end if
    call free_variables(symbol(base)%inner)
    if (program == 0) call scatter_arguments(before)
    if (program > 0 .and. has_transfer) call add(o_call, t_none, n_finish, 0_int64)
    call close_modes()
    if (form /= f_none) then
      call return_result(symbol(s)%result, form)
    else
      call add_plain(o_return, t_none)
    end if
    call close_procedure()
    call write_regions()
  end subroutine write_procedure

  ! A local variable of a structure with initial values or allocatable components begins in front of the first statement with its name
  ! and ends there for each return in front of it. So a procedure that often returns early does nothing for it. Labels could
  ! lead around this place, and internal procedures could use the variable
  subroutine find_late(n)
    integer, intent(in) :: n
    integer :: part, child, last, e, s, i, number
    logical :: has_return
    part = child_of_kind(n, r_execution_part)
    if (part == 0 .or. node(n)%last == 0) return
    last = node(node(n)%last)%token
    do i = statement_of(node(part)%token), statement_of(last)
      if (statement(i)%label /= 0) return
    end do
    child = node(part)%child
    do while (child > 0)
      if (node(child)%kind == r_entry_stmt) return
      child = node(child)%next
    end do
    has_return = .false.
    child = node(part)%child
    do while (child > 0)
      i = last
      if (node(child)%next > 0) i = node(node(child)%next)%token
      e = 0
      if (has_return) e = scope(symbol(node(n)%symbol)%inner)%first
      do while (e > 0)
        s = entry(e)%symbol
        e = entry(e)%next
        if (late_count == most_late) return
        if (.not. can_be_late(s, scope(symbol(node(n)%symbol)%inner)%owner)) cycle
        number = times_named(s, node(n)%token, node(part)%token)
        if (number /= 1 .or. times_named(s, node(part)%token, node(child)%token) > 0) cycle
        if (times_named(s, node(child)%token, i) == 0) cycle
        late_count = late_count + 1
        late_object(late_count) = s
        late_node(late_count) = child
        object(s)%is_open = .true.                   ! so that open_variables leaves it out
        object(s)%home = h_none
      end do
      if (.not. has_return) has_return = holds_return(child)
      child = node(child)%next
    end do
  end subroutine find_late

  function can_be_late(s, owner) result(answer)
    integer, intent(in) :: s, owner
    logical :: answer
    integer :: type
    answer = .false.
    if (symbol(s)%kind /= s_variable .or. symbol(s)%rank /= 0 .or. symbol(s)%argument > 0) return
    if (symbol(s)%is_saved .or. symbol(s)%is_allocatable .or. symbol(s)%is_pointer .or. symbol(s)%is_procedure) return
    if (symbol(s)%address > 0 .or. storage(s)%group > 0 .or. symbol(s)%alignment > 0 .or. symbol(s)%allocator > 0) return
    if (scope(symbol(s)%scope)%owner /= owner .or. owner == 0) return
    if (symbol(owner)%result == s) return
    type = symbol(s)%type
    if (type == 0) return
    if (types(type)%base /= b_derived .or. types(type)%is_class) return
    if (has_final(type)) return                      ! its procedure would run for each return
    answer = needs_free(type) .or. has_start(type)
  end function can_be_late

  function times_named(s, from, behind) result(number)         ! the name of s in the tokens from ... behind - 1
    integer, intent(in) :: s, from, behind
    integer :: number, i
    number = 0
    do i = from, behind - 1
      if (token(i)%kind == k_name .and. token(i)%value == symbol(s)%name) number = number + 1
    end do
  end function times_named

  recursive function holds_return(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: child
    answer = node(n)%kind == r_return_stmt
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      answer = holds_return(child)
      child = node(child)%next
    end do
  end function holds_return

  ! The statements, and a block for each late variable from its first statement to the end: return leaves the innermost one
  subroutine write_with_late(part, place)
    integer, intent(in) :: part, place
    integer :: child, i
    child = node(part)%child
    i = 1
    do while (child > 0)
      do while (i <= late_count)
        if (late_node(i) /= child) exit
        object(late_object(i))%is_open = .false.
        call open_local(late_object(i))
        call open_block(o_block)
        return_depth = depth
        i = i + 1
      end do
      call write_statement(child)
      child = node(child)%next
    end do
    do i = late_count, 1, -1
      call close_block()
      call free_variable(place, late_object(i))
      object(late_object(i))%home = h_none           ! free_variables leaves it out
    end do
  end subroutine write_with_late

  ! ------ Arguments. If internal procedures can use them, they are copied from the parameters into the local memory

  subroutine place_arguments(s, form, has_inner)
    integer, intent(in) :: s, form
    logical, intent(in) :: has_inner
    integer :: e, d, i, way
    integer(int64) :: number
    number = 0
    if (form > f_value) number = 1
    if (symbol(s)%arguments > 0) then
      e = scope(symbol(s)%inner)%first
      do i = 1, symbol(s)%arguments
        d = entry(e)%symbol
        way = passing_of(d, .not. takes_addresses(s))
        object(d)%unit = this_unit
        object(d)%length = -1
        object(d)%lower = -1
        object(d)%home = h_parameter
        object(d)%place = number
        if (way == f_value) object(d)%home = h_value
        if (way == f_text) object(d)%place = number + 1
        if (way == f_raw_text) object(d)%place = number + 1
        if (has_inner) call copy_parameter(d, way)
        number = number + parameter_count(d)
        e = entry(e)%next
      end do
    end if
    if (.not. is_internal(s)) return
    call open_address(link_place)
    call load_parameter(number)
    call add_plain(o_store, t_u64)
    call set_link(unit_scope(scope(this_unit)%outer))
  end subroutine place_arguments

  subroutine copy_parameter(d, way)
    integer, intent(in) :: d, way
    integer(int64) :: number, place
    integer :: type
    if (way == f_none) return
    number = object(d)%place
    type = t_u64
    if (way == f_value) type = ir_type(symbol(d)%type)
    call open_value(place, type)
    call add(o_parameter, t_none, 0, number)
    call add_plain(o_load, type)
    call add_plain(o_store, type)
    object(d)%place = place
    object(d)%home = h_indirect
    if (way == f_value) object(d)%home = h_local
    if (way /= f_text .and. way /= f_raw_text) return
    call open_address(place)
    call add(o_parameter, t_none, 0, number - 1)
    call add_plain(o_load, t_i32)
    call add_plain(o_store, t_i32)
    object(d)%length = place
  end subroutine copy_parameter

  ! ------ The result of a function: a value, or memory of the caller for a value or a box

  subroutine open_result(p, r, form, has_inner)      ! p: the function
    integer, intent(in) :: p, r, form
    logical, intent(in) :: has_inner
    integer(int64) :: place
    integer :: k
    type(statement_record) :: statement
    if (r == 0) return
    object(r)%unit = this_unit
    if (has_mixed_results(form)) then                ! memory for the largest one
      call reserve_local(32_int64, 16, object(r)%place)
      object(r)%home = h_local
      return
    else if (form == f_value) then
      call reserve_local(8_int64, 8, object(r)%place)
      object(r)%home = h_local
      return
    else if (form == f_address) then
      object(r)%home = h_parameter
      object(r)%place = 0
      if (has_inner) call copy_parameter(r, form)
      if (symbol(r)%is_procedure) return
      if (has_start(symbol(r)%type)) call renew_components(r)
      return
    end if
    call open_needed(r)
    if (symbol(r)%is_allocatable .or. symbol(r)%is_pointer) then
      call reserve_local(variable_bytes(r), 8, object(r)%place)
      object(r)%home = h_local
      call open_new_box(r)
      if (symbol(r)%is_allocatable) then             ! without an ALLOCATE the caller gets an array of size zero, not a random one
        do k = 1, symbol(r)%rank
          call set_local(object(r)%place + dimension_place(k, d_extent), t_i64, 0_int64)
        end do
      end if
      return
    end if
    call open_statement(statement)                   ! memory that lives until the statement with the call ends
    if (is_text(r) .and. types(symbol(r)%type)%length < 0 .and. symbol(r)%length == 0) then      ! *: the caller gives it
      call open_address(place)
      call load_parameter(0_int64)
      call load_box_field(d_length, t_i32)
      call add_plain(o_store, t_i32)
      object(r)%length = place
    end if
    call store_length(r)
    if (object(r)%is_box) then
      call reserve_local(variable_bytes(r), 8, object(r)%place)
      object(r)%home = h_local
      call store_text_bytes(r, object(r)%place)
      call store_declared_bounds(r, object(r)%place)
      call add(o_local, t_none, 0, object(r)%place)
      call write_bytes_of_box(object(r)%place, symbol(r)%rank)
      call take_for_caller()
      call add_plain(o_store, t_u64)
    else
      call open_address(place)
      if (object(r)%length >= 0) then
        call load_local(object(r)%length, t_i32)
        call convert(t_i32, t_i64)
      else if (is_fixed_result(p)) then
        call load_parameter(0_int64)
      else
        call add(o_constant, t_i64, 0, symbol(r)%elements*bytes_of(symbol(r)%type))
      end if
      if (.not. is_fixed_result(p)) call take_for_caller()
      call add_plain(o_store, t_u64)
      object(r)%home = h_indirect
      object(r)%place = place
    end if
    call close_kept(statement)
    if (has_start(symbol(r)%type)) call renew_components(r)
  end subroutine open_result

  function has_mixed_results(form) result(answer)    ! of entries: values, and others in memory of the caller such as complex ones
    integer, intent(in) :: form
    logical :: answer
    integer :: i, r
    logical :: is_single
    answer = .false.
    do i = 1, entry_results
      r = entry_result(i)
      if (symbol(r)%rank /= 0 .or. is_box(r) .or. symbol(r)%is_procedure .or. symbol(r)%type == 0) return
      if (types(symbol(r)%type)%base >= b_character) return
      is_single = is_value_type(symbol(r)%type) .and. .not. is_wide(symbol(r)%type)
      if (is_single .neqv. form == f_value) answer = .true.
    end do
  end function has_mixed_results

  subroutine close_kept(statement)                   ! without giving back the memory
    type(statement_record), intent(in) :: statement
    type(statement_record) :: inner
    call open_statement(inner)
    inner%prepared = statement%prepared
    inner%uses_temporary = .false.
    call close_statement(inner)
  end subroutine close_kept

  subroutine return_result(r, form)
    integer, intent(in) :: r, form
    integer(int64) :: from
    integer :: k, rank
    if (form == f_value) then
      call write_home(r)
      call add_plain(o_load, ir_type(symbol(r)%type))
      call add_plain(o_return, ir_type(symbol(r)%type))
      return
    else if (form == f_address) then
      if (has_mixed_results(form)) then
        call load_parameter(0_int64)
        call write_home(r)
        call add(o_constant, t_u64, 0, bytes_of(symbol(r)%type))
        call add_plain(o_copy_memory, t_none)
      end if
      call add_plain(o_return, t_none)
      return
    end if
    rank = symbol(r)%rank
    if (rank > 0 .and. .not. object(r)%is_box .and. types(symbol(r)%type)%base /= b_character) then
      call add_plain(o_return, t_none)               ! is_fixed_result: the caller has the memory and knows the shape
      return
    end if
    if (object(r)%is_box) then
      call load_parameter(0_int64)
      call write_home(r)
      call add(o_constant, t_u64, 0, variable_bytes(r))
      call add_plain(o_copy_memory, t_none)
      if (symbol(r)%is_allocatable) then             ! into memory that the caller gives back
        call load_parameter(0_int64)
        call add(o_call, t_none, n_make_result, 1_int64)
      end if
    else
      call reserve_local(box_bytes(rank, .false.), 8, from)
      call add(o_local, t_none, 0, from)
      call write_home(r)
      call add_plain(o_store, t_u64)
      call store_text_bytes(r, from)
      call store_kind_of_box(from, rank, (symbol(r)%type))
      if (rank > 0) call store_declared_bounds(r, from)
      do k = 1, rank                                 ! the first index of a value is 1
        call set_local(from + dimension_place(k, d_lower), t_i64, 1_int64)
      end do
      call load_parameter(0_int64)
      call add(o_local, t_none, 0, from)
      call add(o_constant, t_u64, 0, box_bytes(rank, .false.))
      call add_plain(o_copy_memory, t_none)
    end if
    call add_plain(o_return, t_none)
  end subroutine return_result

  ! ------ Local variables

  ! ------ Saved variables whose first value has to be calculated, at the beginning of the program

  subroutine calculate_data()
    integer :: i, s
    integer(int64) :: address
    type(statement_record) :: statement
    do i = 1, lates
      s = late(i)
      call open_statement(statement)
      call open_address(address)
      call write_home(s)
      call add_plain(o_store, t_u64)
      if (symbol(s)%start > 0) call store_start(s, address, symbol(s)%start)
      if (symbol(s)%start == 0) call renew_components(s)
      call close_statement(statement)
    end do
  end subroutine calculate_data

  ! The first thread ends with the program, so fortrt_temporaries need not free its first piece of memory after each statement
  subroutine keep_first_piece()
    call add(o_call, t_i64, n_thread_memory, 0_int64)
    call add(o_constant, t_i64, 0, 1_int64)
    call add_plain(o_store, t_i64)
  end subroutine keep_first_piece

  ! The procedure start without a main program. Its parameter is 0 when the library is loaded, before C uses it, and 1 at the end
  subroutine write_library_start(program)
    integer, intent(in) :: program
    call begin_unit(0)
    call open_procedure(n_start)
    call add(o_parameter, t_none, 0, 0_int64)
    call add_plain(o_load, t_i32)
    call add_number(o_equal, t_i32, 0_int64)
    call open_block(o_if)
    writes_first_values = .true.
    call calculate_data()
    call run_data_statements(program)
    writes_first_values = .false.
    call keep_first_piece()
    call add_plain(o_return, t_none)
    call close_block()
    if (has_transfer) call add(o_call, t_none, n_finish, 0_int64)
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_library_start

  subroutine run_data_statements(n)                  ! of all procedures
    integer, intent(in) :: n
    integer :: i, set
    if (n == 0) return
    do i = 1, nodes
      if (node(i)%kind /= r_data_stmt) cycle
      if (is_text_elsewhere(i)) cycle
      set = node(i)%child
      do while (set > 0)
        call run_data_set(set)
        set = node(set)%next
      end do
    end do
  end subroutine run_data_statements

  ! data a, b(1:3) / 1.0, 3*2.0 /. The values are assigned one after the other
  subroutine run_data_set(set)
    integer, intent(in) :: set
    integer :: n, value
    integer(int64) :: times
    value = node(set)%child
    do while (value > 0)
      if (node(value)%kind == r_data_stmt_value) exit
      value = node(value)%next
    end do
    n = value
    do while (n > 0)
      if (node(n)%kind == r_data_stmt_value) call check_data_value(node(node(n)%child)%child)
      n = node(n)%next
    end do
    times = 0
    n = node(set)%child
    do while (n > 0)
      if (node(n)%kind == r_data_stmt_object) call set_data_object(node(n)%child, value, times)
      n = node(n)%next
    end do
  end subroutine run_data_set

  recursive subroutine check_data_value(n)           ! no calculation with variables. A name can be the target of a pointer
    integer, intent(in) :: n
    integer :: part
    if (node(n)%kind == e_structure) then
      part = node(node(n)%child)%next
      do while (part > 0)
        call check_data_value(part)
        part = node(part)%next
      end do
    else if (node(n)%kind == e_binary .or. node(n)%kind == e_unary) then
      if (.not. is_constant_expression(n)) call reject(node(n)%token, 'has to be constant')
    end if
  end subroutine check_data_value

  subroutine next_value(value, times, constant)      ! value: node of the present one, times: how often it was used
    integer, intent(inout) :: value
    integer(int64), intent(inout) :: times
    integer, intent(out) :: constant
    integer(int64) :: count
    logical :: is_known
    integer :: first
    do
      if (value == 0) call reject(1, 'data: values missing')
      first = node(node(value)%child)%child
      constant = first
      count = 1
      if (node(node(value)%child)%next > 0) then     ! 3*2.0
        call find_value(first, count, is_known)
        constant = node(node(node(value)%child)%next)%child
      end if
      if (times < count) exit
      value = node(value)%next
      times = 0
    end do
    times = times + 1
  end subroutine next_value

  recursive subroutine set_data_object(n, value, times)
    integer, intent(in) :: n
    integer, intent(inout) :: value
    integer(int64), intent(inout) :: times
    integer :: constant, control, s, a, kind
    integer(int64) :: i, first, last, step, rounds, count, address, keep
    logical :: is_known, is_single
    type(statement_record) :: around
    if (node(n)%kind == e_typed) return              ! integer :: i = 1, 3
    if (node(n)%kind == e_implied_do) then
      control = node(n)%child
      do while (.not. is_control(control))
        control = node(control)%next
      end do
      s = node(control)%symbol
      a = node(control)%next
      call find_value(a, first, is_known)
      if (is_known) call find_value(node(a)%next, last, is_known)
      step = 1
      if (is_known .and. node(node(a)%next)%next > 0) call find_value(node(node(a)%next)%next, step, is_known)
      if (.not. is_known) call reject(node(a)%token, 'has to be constant')
      kind = symbol(s)%kind
      a = node(n)%child
      is_single = node(a)%next == control .and. node(a)%rank == 0 .and. node(a)%kind /= e_implied_do
      i = first
      rounds = 0
      if (step > 0 .and. first <= last .or. step < 0 .and. first >= last) rounds = (last - first)/step + 1
      do while (rounds > 0)
        if (is_single) then
          call next_value(value, times, constant)
          call count_same(value, times, keep)
          keep = min(keep, rounds)
          times = times - 1
          if (keep >= long_loop) then
            symbol(s)%kind = kind
            symbol(s)%is_known = .false.
            call set_data_loop((node(n)%child), s, constant, i, step, keep)
            times = times + keep
            rounds = rounds - keep
            if (rounds > 0) i = i + keep*step        ! behind the last one can be no number
            cycle
          end if
        end if
        symbol(s)%kind = s_constant                  ! the index is known for each round
        symbol(s)%is_known = .true.
        symbol(s)%value = i
        a = node(n)%child
        do while (a /= control)
          call set_data_object(a, value, times)
          a = node(a)%next
        end do
        rounds = rounds - 1
        if (rounds > 0) i = i + step
      end do
      symbol(s)%kind = kind
      symbol(s)%is_known = .false.
      return
    end if
    if (types(node(n)%type)%base == b_nothing) return
    call open_statement(around)
    if (node(n)%kind == e_member .and. has_attribute(n, .true.)) then
      call next_value(value, times, constant)
      call write_pointer_assignment(n, constant, -1_int64)
    else if (node(n)%rank == 0) then
      call next_value(value, times, constant)
      if (node(n)%kind == e_name .and. is_procedure_value(n)) then
        call write_pointer_assignment(n, constant, -1_int64)
      else
        call fit_text(constant, (node(n)%type))
        call assign_constant(n, constant)
      end if
    else if (node(n)%kind /= e_name) then
      call set_data_part(n, value, times)
    else
      s = node(n)%symbol
      if (symbol(s)%is_pointer) then
        call next_value(value, times, constant)
        call write_pointer_assignment(n, constant, -1_int64)
        call close_statement(around)
        return
      end if
      if (object(s)%is_box) call reject(node(n)%token, 'not supported in data')
      call open_address(address)
      call write_home(s)
      call add_plain(o_store, t_u64)
      count = symbol(s)%elements
      do while (count > 0)
        call next_value(value, times, constant)
        call fit_text(constant, (symbol(s)%type))
        call count_same(value, times, keep)
        keep = min(keep, count)
        times = times + keep - 1
        count = count - keep
        call store_elements(s, address, constant, keep)
      end do
    end if
    call close_statement(around)
  end subroutine set_data_object

  subroutine set_data_loop(n, s, constant, first, step, count)   ! data (a(i), i = 1, 100000) / 100000*0 /
    integer, intent(in) :: n, s, constant
    integer(int64), intent(in) :: first, step, count
    integer(int64) :: rest
    integer :: type
    type(object_record) :: before
    type(statement_record) :: around
    call open_statement(around)
    before = object(s)
    type = ir_type(symbol(s)%type)
    object(s)%home = h_local
    object(s)%unit = this_unit
    call reserve_local(16_int64, 8, object(s)%place)
    call write_home(s)
    call add(o_constant, t_i64, 0, first)
    call convert(t_i64, type)
    call add_plain(o_store, type)
    call reserve_local(8_int64, 8, rest)
    call set_local(rest, t_i64, count)
    call open_counted_loop(rest)
    call fit_text(constant, (node(n)%type))
    call assign_constant(n, constant)
    call write_home(s)
    call write_home(s)
    call add_plain(o_load, type)
    call add(o_constant, t_i64, 0, step)
    call convert(t_i64, type)
    call add_plain(o_add, type)
    call add_plain(o_store, type)
    call close_counted_loop(rest)
    object(s) = before
    call close_statement(around)
  end subroutine set_data_loop

  subroutine set_data_part(n, value, times)          ! data a(1:5:2), x%b / ... /
    integer, intent(in) :: n
    integer, intent(inout) :: value
    integer(int64), intent(inout) :: times
    integer(int64) :: count, keep, box, number, address, rest
    integer :: constant, copy
    call count_elements(n, count)
    if (count < 0) call reject(node(n)%token, 'the number of elements has to be constant')
    call open_address(box)                           ! with a vector as index: of a copy
    call write_box(n, .false.)
    call add_plain(o_store, t_u64)
    call reserve_local(8_int64, 8, address)
    call reserve_local(8_int64, 8, rest)
    call reserve_local(8_int64, 8, number)
    call set_local(number, t_i64, 0_int64)
    do while (count > 0)
      call next_value(value, times, constant)
      call fit_text(constant, (node(n)%type))
      call count_same(value, times, keep)
      keep = min(keep, count)
      times = times + keep - 1
      count = count - keep
      call set_local(rest, t_i64, keep)
      call open_counted_loop(rest)
      call add(o_local, t_none, 0, address)
      call load_local(number, t_i64)
      call load_local(box, t_u64)
      call add(o_call, t_i64, n_element, 2_int64)
      call add_plain(o_store, t_u64)
      call store_value(address, node(n)%type, constant_length(node(n)%type), constant, .true.)
      call change_local(number, t_i64, o_add, 1_int64)
      call close_counted_loop(rest)
    end do
    if (.not. has_vector(n)) return
    call new_node(e_parentheses, (node(n)%token), copy)
    node(copy)%child = n
    node(copy)%type = node(n)%type
    node(copy)%rank = node(n)%rank
    call set_prepared(copy, p_box, box)
    call write_assignment(n, copy)
  end subroutine set_data_part

  subroutine count_same(value, times, count)         ! how often the present value can still be used, with this time
    integer, intent(in) :: value
    integer(int64), intent(in) :: times
    integer(int64), intent(out) :: count
    logical :: is_known
    count = 1
    if (node(node(value)%child)%next > 0) call find_value(node(node(value)%child)%child, count, is_known)
    count = count - times + 1
  end subroutine count_same

  subroutine store_elements(s, address, constant, times)         ! moves the address behind them
    integer, intent(in) :: s, constant
    integer(int64), intent(in) :: address, times
    integer(int64) :: rest
    if (times > 1) then
      call reserve_local(8_int64, 8, rest)
      call set_local(rest, t_i64, times)
      call open_counted_loop(rest)
    end if
    call store_value(address, symbol(s)%type, constant_length(symbol(s)%type), constant, .true.)
    call change_local(address, t_u64, o_add, bytes_of(symbol(s)%type))
    if (times > 1) call close_counted_loop(rest)
  end subroutine store_elements

  function is_pointer_name(n) result(answer)         ! p or a%p
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_name .and. node(n)%kind /= e_member) return
    if (node(n)%symbol > 0) answer = symbol(node(n)%symbol)%is_pointer             ! none: z%re
  end function is_pointer_name

  subroutine assign_constant(a, constant)
    integer, intent(in) :: a, constant
    integer(int64) :: address
    if (node(a)%kind == e_name .and. types(node(constant)%type)%base == b_nothing) return
    if (is_pointer_name(a) .and. is_designator(constant)) then
      call open_address(address)
      call write_box_address(a)
      call add_plain(o_store, t_u64)
      call widen_box(short_box_of(a), address)
      call store_pointer(address, constant, node(a)%rank, types(node(a)%type)%is_class .or. types(node(a)%type)%base == b_any)
      call narrow_box(short_box_of(a), address)
      return
    end if
    call open_address(address)
    call write_address(a)
    call add_plain(o_store, t_u64)
    call store_value(address, node(a)%type, constant_length(node(a)%type), constant, .true.)
  end subroutine assign_constant

  ! ------ Statements

  recursive subroutine write_statements(n)           ! all in a block
    integer, intent(in) :: n
    integer :: child
    child = node(n)%child
    do while (child > 0)
      call write_statement(child)
      child = node(child)%next
    end do
  end subroutine write_statements

  recursive subroutine write_statement(n)
    integer, intent(in) :: n
    integer(int64) :: top
    logical :: has_labels
    type(statement_record) :: around
    top = local_top                                  ! what a statement needs for its values is free behind it
    call write_label(n)
    select case (node(n)%kind)
    case (r_format_stmt, r_continue_stmt, r_entry_stmt, r_include_stmt, r_data_stmt, r_namelist_stmt, r_equivalence_stmt)
      if (node(n)%kind == r_entry_stmt .and. n == first_entry) call add(o_label, t_none, entry_label, 0_int64)
    case (r_if_construct)
      call open_statement(around)
      call write_if(node(n)%child)
      call close_statement(around)
    case (r_do_construct)
      call open_statement(around)
      call write_loop(node(n)%child)
      call close_statement(around)
    case (r_case_construct)
      call open_statement(around)
      call write_selection(node(n)%child)
      call close_statement(around)
    case (r_where_construct)
      call write_where(n, -1_int64)
    case (r_associate_construct)
      call write_associate(n)
    case (r_block_construct)
      call write_block(n)
    case (r_directive_construct)
      call write_directive(n)
    case (r_directive_declaration_stmt)
    case (r_select_type_construct, r_select_rank_construct)
      call write_type_selection(n)
    case (r_critical_construct, r_change_team_construct)
      call write_critical(n)
    case (r_exit_stmt)
      call leave(n, .true.)
    case (r_cycle_stmt)
      call leave(n, .false.)
    case (r_return_stmt)
      if (node(n)%child > 0) call store_alternate(node(n)%child)
      call free_blocks(0)
      call branch(return_depth, .false.)
    case (r_goto_stmt)
      call write_jump(node(n)%child)
    case default
      has_labels = has_alternate(n)
      if (has_labels) call reserve_local(8_int64, 8, alternate_place)
      if (has_labels) call set_local(alternate_place, t_i32, 0_int64)
      call open_statement(around)
      call clear_image_statuses(n)
      call write_action(n)
      call close_statement(around)
      if (is_transfer(node(n)%kind)) call jump_behind_transfer()
      if (has_labels) call jump_behind_call(node(node(n)%child)%child)
    end select
    local_top = top
  end subroutine write_statement

  function has_alternate(n) result(answer)           ! call s(*10)
    integer, intent(in) :: n
    logical :: answer
    integer :: a
    answer = .false.
    if (node(n)%kind /= r_call_stmt) return
    a = node(node(n)%child)%child
    do while (a > 0)
      if (node(a)%kind == e_alternate) answer = .true.
      a = node(a)%next
    end do
  end function has_alternate

  subroutine jump_behind_call(first)
    integer, intent(in) :: first
    integer :: a
    integer(int64) :: number
    number = 0
    a = first
    do while (a > 0)
      if (node(a)%kind == e_alternate) then
        number = number + 1
        call load_local(alternate_place, t_i32)
        call add_number(o_equal, t_i32, number)
        call open_block(o_if)
        call write_jump(node(a)%child)
        call close_block()
      end if
      a = node(a)%next
    end do
  end subroutine jump_behind_call

  recursive subroutine store_alternate(value)        ! return value
    integer, intent(in) :: value
    integer :: e, i, d
    type(statement_record) :: around
    if (this_procedure == 0) return
    if (symbol(this_procedure)%arguments <= 0) return
    e = scope(symbol(this_procedure)%inner)%first
    do i = 1, symbol(this_procedure)%arguments
      d = entry(e)%symbol
      if (symbol(d)%is_star) then
        call open_statement(around)
        call write_home(d)
        call write_as(value, t_i32)
        call add_plain(o_store, t_i32)
        call close_statement(around)
        return
      end if
      e = entry(e)%next
    end do
  end subroutine store_alternate

  subroutine jump_behind_transfer()                  ! err=, end=, eor=
    integer :: i
    do i = 1, size(transfer_label)
      if (transfer_label(i) == 0) cycle
      call load_local(transfer_status, t_i32)
      if (i == 1) call add_number(o_greater, t_i32, 0_int64)
      if (i > 1) call add_number(o_equal, t_i32, int(1 - i, int64))
      call open_block(o_if)
      call write_jump(transfer_label(i))
      call close_block()
    end do
  end subroutine jump_behind_transfer

  recursive subroutine write_action(n)
    integer, intent(in) :: n
    integer :: child
    integer(int64) :: value
    logical :: is_known
    child = node(n)%child
    if (is_transfer(node(n)%kind)) then
      call write_transfer_statement(n)
      return
    end if
    select case (node(n)%kind)
    case (r_assignment_stmt)
      if (node(n)%symbol > 0) then
        call write_statement_call(n, node(n)%symbol, 0, child, -1_int64)
      else
        if (simd_directive > 0 .and. node(child)%kind == e_name) has_free_sum = is_simd_sum(node(child)%symbol)
        call write_assignment(child, node(child)%next)
        has_free_sum = .false.
      end if
    case (r_pointer_assignment_stmt)
      call write_pointer_assignment(child, (node(child)%next), -1_int64)
    case (r_nullify_stmt)
      do while (child > 0)
        call nullify_pointer(node(child)%child)
        child = node(child)%next
      end do
    case (r_call_stmt)
      if (node(child)%kind == e_intrinsic) then
        call write_intrinsic_call(child)
      else
        call write_statement_call(child, node(child)%symbol, node(child)%child, node(node(child)%child)%next, -1_int64)
      end if
    case (r_if_stmt)
      call find_value(child, value, is_known)
      if (is_known) is_known = value == 0
      if (.not. is_known) call write_if_statement(child)       ! otherwise what it calls need not exist
    case (r_where_stmt)
      call write_where(n, -1_int64)
    case (r_forall_stmt)
      call write_forall(child, node(child)%next)
    case (r_forall_construct)
      call write_forall(child_of_kind(child, r_concurrent_header), node(child)%next)
    case (r_computed_goto_stmt)
      call write_computed_jump(child)
    case (r_assign_stmt)
      call write_address(node(child)%next)
      call add(o_constant, ir_type(node(node(child)%next)%type), 0, int(token(node(child)%token)%value, int64))
      call add_plain(o_store, ir_type(node(node(child)%next)%type))
    case (r_assigned_goto_stmt)
      call write_assigned_jump(child)
    case (r_arithmetic_if_stmt)
      call write_arithmetic_if(child)
    case (r_stop_stmt, r_error_stop_stmt)
      call write_stop(child, node(n)%kind == r_error_stop_stmt)
    case (r_pause_stmt)
      call write_pause(child)
    case (r_allocate_stmt)
      call write_allocations(n)
    case (r_deallocate_stmt)
      call write_deallocations(n)
    case (r_sync_all_stmt, r_sync_images_stmt, r_sync_memory_stmt, r_sync_team_stmt)
      call clear_status(n)
    case (r_form_team_stmt)
      call clear_status(n)
      call write_address(node(child)%next)
      call write_as(node(child)%child, t_i64)
      call add(o_call, t_i64, n_form_team, 1_int64)
      call add_plain(o_store, t_i64)
    case (r_event_post_stmt, r_event_wait_stmt)
      call write_event(n, child)
    case (r_lock_stmt, r_unlock_stmt)
      call write_lock(n, child)
    case (r_fail_image_stmt)                         ! the others would go on without it
      call write_stop(0, .false.)
    case default
      call reject(node(n)%token, 'statement not supported here')
    end select
  end subroutine write_action

  ! ------ Labels

  subroutine write_label(n)                          ! if the statement that begins here has one
    integer, intent(in) :: n
    integer :: i, label
    if (n == 0) return
    i = statement_of(node(n)%token)
    if (statement(i)%label == 0 .or. statement(i)%first /= node(n)%token) return
    if (node(n)%kind == r_format_stmt) return
    call find_label(statement(i)%label, label)
    call add(o_label, t_none, label, 0_int64)
  end subroutine write_label

  subroutine find_label(value, label)                ! of the program: its number in the output
    integer, intent(in) :: value
    integer, intent(out) :: label
    if (unit_with(value) /= units) then
      labels = labels + 1
      number_of(value) = labels
      unit_with(value) = units
    end if
    label = number_of(value)
  end subroutine find_label

  function holds_label(first, name) result(answer)   ! the construct has a statement with this label. first: its first statement
    integer, intent(in) :: first, name
    logical :: answer
    integer :: n, i
    n = first
    do while (node(n)%next > 0)
      n = node(n)%next
    end do
    answer = .false.
    do i = statement_of(node(first)%token) + 1, statement_of(node(n)%token)
      if (statement(i)%label == name) answer = .true.
    end do
  end function holds_label

  subroutine write_jump(n)                           ! n: node of a label
    integer, intent(in) :: n
    integer :: label, i
    do i = loops, 1, -1
      if (holds_label(loop_first(i), token(node(n)%token)%value)) exit
    end do
    call free_blocks(i)
    call find_label(token(node(n)%token)%value, label)
    call add(o_jump, t_none, label, 0_int64)
  end subroutine write_jump

  function is_in_procedure(name) result(answer)      ! a parallel construct has a procedure of its own, and others outside
    integer, intent(in) :: name
    logical :: answer
    answer = .true.
    if (node(written_part)%kind == r_directive_construct) answer = has_label(written_part, name)
    if (answer) answer = .not. is_in_team(node(written_part)%child, name)
  end function is_in_procedure

  recursive function is_in_team(first, name) result(answer)      ! in a parallel construct behind or in one of these statements
    integer, intent(in) :: first, name
    logical :: answer
    integer :: n
    answer = .false.
    n = first
    do while (n > 0 .and. .not. answer)
      if (node(n)%kind == r_directive_construct .and. node(n)%type == d_parallel) then
        answer = has_label(n, name)
      else
        answer = is_in_team(node(n)%child, name)
      end if
      n = node(n)%next
    end do
  end function is_in_team

  function has_label(construct, name) result(answer)
    integer, intent(in) :: construct, name
    logical :: answer
    integer :: n, i, first
    answer = .false.
    n = child_of_kind(construct, r_block)
    if (n == 0) return
    if (node(n)%child == 0) return
    first = statement_of(node(node(n)%child)%token)
    do while (node(n)%child > 0)                     ! the last statement in it, also if a loop is the last one of the block
      n = node(n)%child
      do while (node(n)%next > 0)
        n = node(n)%next
      end do
    end do
    do i = first, statement_of(node(n)%token)
      if (statement(i)%label == name) answer = .true.
    end do
  end function has_label

  subroutine write_assigned_jump(value)              ! go to i, behind it the labels that i can have
    integer, intent(in) :: value
    integer :: child, i
    child = node(value)%next
    do while (child > 0)
      i = token(node(child)%token)%value
      if (is_in_procedure(i)) then
        call write_as(value, t_i64)
        call add_number(o_equal, t_i64, int(i, int64))
        call open_block(o_if)
        call write_jump(child)
        call close_block()
      end if
      child = node(child)%next
    end do
  end subroutine write_assigned_jump

  subroutine write_computed_jump(first)              ! go to (10, 20), n
    integer, intent(in) :: first
    integer :: value, child, label
    integer(int64) :: number, count, place
    type(statement_record) :: around
    value = first
    count = 0
    do while (node(value)%kind == 0)
      count = count + 1
      value = node(value)%next
    end do
    call open_address(place)
    call open_statement(around)
    call write_as(value, t_i64)
    call close_statement(around)
    call add_plain(o_store, t_i64)
    call load_local(place, t_i64)
    call add(o_switch, t_none, 0, count)
    child = first
    do number = 1, count
      call find_label(token(node(child)%token)%value, label)
      call add(o_case, t_none, label, number)
      child = node(child)%next
    end do
  end subroutine write_computed_jump

  subroutine write_arithmetic_if(value)              ! if (a) 10, 20, 30
    integer, intent(in) :: value
    integer(int64) :: place
    integer :: type, label
    type(statement_record) :: around
    type = ir_type(node(value)%type)
    call open_value(place, type)
    call open_statement(around)
    call write_value(value)
    call close_statement(around)
    call add_plain(o_store, type)
    label = node(value)%next
    call load_local(place, type)
    call add_number(o_less, type, 0_int64)
    call open_block(o_if)
    call write_jump(label)
    call close_block()
    label = node(label)%next
    call load_local(place, type)
    call add_number(o_equal, type, 0_int64)
    call open_block(o_if)
    call write_jump(label)
    call close_block()
    call write_jump(node(label)%next)
  end subroutine write_arithmetic_if

  subroutine write_quiet(n)                          ! 0: without quiet=
    integer, intent(in) :: n
    if (n > 0) then
      call write_as(n, t_i32)
    else
      call add(o_constant, t_i32, 0, 0_int64)
    end if
  end subroutine write_quiet

  subroutine write_stop(code, is_error)              ! stop, stop 'text', error stop 3, quiet = .true.
    integer, intent(in) :: code
    logical, intent(in) :: is_error
    integer :: value, usual, quiet
    logical :: is_text
    usual = 0
    if (is_error) usual = 1
    value = 0
    quiet = code
    if (code > 0) then
      if (node(code)%kind == r_stop_code) then
        value = node(code)%child
        quiet = node(code)%next
      end if
    end if
    is_text = .false.
    if (value > 0) is_text = types(node(value)%type)%base == b_character
    if ((is_extended .or. is_linked) .and. (value > 0 .or. is_error)) then      ! STOP 3, ERROR STOP text as gfortran writes them
      if (value > 0 .and. .not. is_text) then        ! the last argument first
        call write_quiet(quiet)
        call add(o_constant, t_i32, 0, int(usual, int64))
        call write_as(value, t_i64)
        call add(o_call, t_none, n_announce_number, 3_int64)
      else
        if (is_text) call write_text(value)
        if (value == 0) call add(o_constant, t_i64, 0, 0_int64)
        if (value == 0) call add(o_constant, t_i64, 0, 0_int64)
        call write_quiet(quiet)
        call add(o_constant, t_i32, 0, int(usual, int64))
        call add(o_call, t_none, n_announce_text, 4_int64)
      end if
    else if (is_text) then
      call write_text(value)
      call add(o_call, t_none, n_end_text, 2_int64)
    end if
    if (is_text) value = 0
    if (has_transfer) call add(o_call, t_none, n_finish, 0_int64)
    if (value > 0) call write_as(value, t_i64)
    if (value == 0) call add(o_constant, t_i64, 0, int(usual, int64))
    call add(o_call, t_none, n_stop, 1_int64)
  end subroutine write_stop

  subroutine write_pause(code)
    integer, intent(in) :: code
    integer :: value
    if (code == 0) then
      call add(o_constant, t_i64, 0, 0_int64)
      call add(o_constant, t_i64, 0, 0_int64)
      call add(o_call, t_none, n_pause_text, 2_int64)
      return
    end if
    value = node(code)%child
    if (types(node(value)%type)%base == b_character) then
      call write_text(value)
      call add(o_call, t_none, n_pause_text, 2_int64)
    else
      call write_as(value, t_i64)
      call add(o_call, t_none, n_pause_number, 1_int64)
    end if
  end subroutine write_pause

  ! ------ Calls of subroutines

  ! head: name or a%b, 0 for an assignment. mask: place of the address of the box of its values in where, -1: all elements
  recursive subroutine write_statement_call(n, s, head, first, mask)
    integer, intent(in) :: n, s, head, first
    integer(int64), intent(in) :: mask
    integer :: rank_from, a, value, before
    type(nest_record) :: nest
    rank_from = 0
    if (symbol(interface_or(s))%is_elemental) then
      if (head > 0) then
        if (node(head)%kind == e_member) then
          if (node(node(head)%child)%rank > 0) rank_from = node(head)%child
        end if
      end if
      a = first
      do while (a > 0)
        value = a
        if (node(a)%kind == e_named) value = node(a)%child
        if (node(value)%rank > 0) then
          if (rank_from == 0) rank_from = value
          if (may_be_missing(rank_from) .or. may_be_empty(rank_from, 0)) rank_from = value
        end if
        a = node(a)%next
      end do
    end if
    if (rank_from == 0) then
      before = prepared_count
      if (head == 0) call save_changed_object(first, node(first)%next)
      call write_call_of(n, s, head, first, -1_int64)
      call forget(before)
      return
    end if
    before = prepared_count
    if (head > 0) then
      if (node(head)%kind == e_member) call prepare(node(head)%child)
    end if
    call set_mask(mask)
    call prepare_changed(s, head, first)
    call prepare_all(first)
    call set_mask(-1_int64)
    call open_extents(rank_from, node(rank_from)%rank, nest)
    a = first
    do while (a > 0 .and. checks_bounds)
      value = a
      if (node(a)%kind == e_named) value = node(a)%child
      if (.not. may_be_empty(value, 0)) call check_shapes(value, 0, nest)
      a = node(a)%next
    end do
    call open_loops(nest)
    if (mask >= 0) then
      call write_box_element(mask, node(rank_from)%rank)
      call add_plain(o_load, t_i32)
      call open_block(o_if)
    end if
    call write_call_of(n, s, head, first, -1_int64)
    if (mask >= 0) call close_block()
    call close_nest(nest)
    call forget(before)
  end subroutine write_statement_call

  recursive subroutine prepare_changed(s, head, first)     ! expressions with elements that the calls for others change
    integer, intent(in) :: s, head, first
    logical :: is_assignment, is_source
    integer :: a, b
    is_assignment = head == 0
    b = first
    if (is_assignment) then
      b = node(first)%next
      call save_changed_object(first, b)
    end if
    do while (b > 0)
      is_source = is_assignment .or. .not. is_designator(b)
      if (.not. is_source .and. node(b)%kind /= e_named) then
        if (has_vector(b)) is_source = is_only_read(s, head, first, b)
      end if
      if (node(b)%rank > 0 .and. is_source .and. node(b)%kind /= e_named) then
        a = first
        do while (a > 0)
          if (a /= b .and. node(a)%rank > 0 .and. is_designator(a)) call prepare_source(a, b)
          a = node(a)%next
        end do
      end if
      b = node(b)%next
    end do
  end subroutine prepare_changed

  function is_only_read(s, head, first, b) result(answer)       ! the argument b of a procedure with a name
    integer, intent(in) :: s, head, first, b
    logical :: answer
    integer :: a, e
    answer = .false.
    if (node(head)%kind /= e_name) return
    e = scope(symbol(interface_or(s))%inner)%first
    a = first
    do while (a > 0 .and. a /= b)
      if (node(a)%kind == e_named) return
      a = node(a)%next
      if (e > 0) e = entry(e)%next
    end do
    if (e > 0) answer = symbol(entry(e)%symbol)%intent == intent_in
  end function is_only_read

  function is_collective(n) result(answer)           ! the value of the only image is already the result
    integer, intent(in) :: n
    logical :: answer
    answer = is_named(n, 'co_sum') .or. is_named(n, 'co_max') .or. is_named(n, 'co_min') .or. is_named(n, 'co_broadcast') .or. &
             is_named(n, 'co_reduce')
  end function is_collective

  function status_place(n) result(place)             ! of the argument stat
    integer, intent(in) :: n
    integer :: place
    place = 3
    if (is_named(n, 'co_reduce')) place = 4
  end function status_place

  recursive subroutine write_intrinsic_call(n)
    integer, intent(in) :: n
    integer :: slot(12)
    integer :: s, i, a, e
    type(nest_record) :: nest
    call fill_intrinsic_slots(n, slot)
    if (intrinsic(node(n)%symbol)%rule == i_move_alloc) then
      call write_move(slot(1), slot(2))
      if (slot(3) > 0) call set_status(slot(3))
      return
    end if
    if (is_named(n, 'c_f_pointer')) then
      call write_c_pointer(slot(1), slot(2), slot(3), slot(4))
      return
    end if
    if (is_named(n, 'c_f_procpointer')) then
      call write_c_procedure_pointer(slot(1), slot(2))
      return
    end if
    if (is_collective(n)) then
      if (slot(status_place(n)) > 0) call set_status(slot(status_place(n)))
      return
    end if
    a = 1
    do while (a < size(slot) .and. slot(a) == 0)
      a = a + 1
    end do
    if (is_named(n, 'system_clock')) then            ! the shortest integer
      if (slot(a) == 0) return                       ! nothing to tell
      do i = 1, 3
        if (slot(i) == 0) cycle
        if (types(node(slot(i))%type)%base /= b_integer) cycle
        if (types(node(slot(a))%type)%base /= b_integer .or. types(node(slot(i))%type)%kind < types(node(slot(a))%type)%kind) &
          a = i
      end do
    end if
    if (slot(a) > 0) call find_library(n, slot(a), s)
    if (slot(a) == 0) call add_library_name(n, s)
    a = 0                                            ! for each element, if the library has only the procedure for one
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      if (slot(i) > 0) then
        if (node(slot(i))%rank > 0 .and. symbol(entry(e)%symbol)%rank == 0 .and. &
            .not. is_library_box(symbol(entry(e)%symbol)%type)) a = slot(i)
      end if
      e = entry(e)%next
    end do
    if (a > 0) then
      if (is_named(n, 'mvbits')) then
        if (node(slot(4))%rank > 0 .and. node(slot(1))%rank > 0 .and. has_vector(slot(1))) call prepare_source(slot(4), slot(1))
      end if
      do i = 1, size(slot)
        if (slot(i) > 0) call prepare(slot(i))
      end do
      call open_nest(a, node(a)%rank, nest)
    end if
    call write_library_call(s, slot, size(slot), -1_int64)
    if (a > 0) call close_nest(nest)
  end subroutine write_intrinsic_call

  subroutine set_status(n)                           ! stat = 0
    integer, intent(in) :: n
    logical :: is_open
    is_open = .false.
    if (node(n)%kind == e_name) is_open = symbol(node(n)%symbol)%is_optional
    if (is_open) then
      call write_presence(node(n)%symbol)
      call open_block(o_if)
    end if
    call write_address(n)
    call add(o_constant, ir_type(node(n)%type), 0, 0_int64)
    call add_plain(o_store, ir_type(node(n)%type))
    if (is_open) call close_block()
  end subroutine set_status

  subroutine set_team_status(n, team, is_number)     ! 1: no team that a reference to an image can name here
    integer, intent(in) :: n, team
    logical, intent(in) :: is_number
    integer(int64) :: place
    call open_address(place)
    if (is_number) then
      call write_as(team, t_i64)
      call add(o_call, t_i64, n_number_status, 1_int64)
    else
      call write_derived(team)
      call add_plain(o_load, t_i64)
      call add(o_call, t_i64, n_team_status, 1_int64)
    end if
    call add_plain(o_store, t_i64)
    call write_address(n)
    call load_local(place, t_i64)
    call convert(t_i64, ir_type(node(n)%type))
    call add_plain(o_store, ir_type(node(n)%type))
  end subroutine set_team_status

  subroutine write_move(from, to)                    ! move_alloc
    integer, intent(in) :: from, to
    integer(int64) :: place, source, origin
    integer :: corank
    logical :: is_class
    is_class = types(node(to)%type)%is_class .or. types(node(to)%type)%base == b_any
    call open_address(place)
    call write_box_address(to)
    call add_plain(o_store, t_u64)
    call widen_box(short_box_of(to), place)
    call free_box(place, node(to)%type, node(to)%rank)
    call open_address(origin)
    call write_box_address(from)
    call add_plain(o_store, t_u64)
    call widen_box(short_box_of(from), origin)
    if (is_class .neqv. (types(node(from)%type)%is_class .or. types(node(from)%type)%base == b_any)) then
      call open_address(source)
      call write_box(from, is_class)
      call add_plain(o_store, t_u64)
    else
      source = origin
    end if
    call load_local(place, t_u64)
    call load_local(source, t_u64)
    call add(o_constant, t_u64, 0, box_bytes(node(to)%rank, is_class))
    call add_plain(o_copy_memory, t_none)
    corank = symbol(node(to)%symbol)%corank
    if (corank > 0) then
      call load_local(place, t_u64)
      call add_offset(cobound_place(node(to)%rank, 1))
      call load_local(origin, t_u64)
      call add_offset(cobound_place(node(to)%rank, 1))
      call add(o_constant, t_u64, 0, int(16*corank, int64))
      call add_plain(o_copy_memory, t_none)
    end if
    call load_local(origin, t_u64)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
    call narrow_box(short_box_of(to), place)
    call narrow_box(short_box_of(from), origin)
    call add_plain(o_fence, t_none)                  ! memory of one object now belongs to another
  end subroutine write_move

  ! c_f_procpointer: the bridge for its interface, and the address where an internal procedure has the local memory around it
  subroutine write_c_procedure_pointer(address, pointer)
    integer, intent(in) :: address, pointer
    integer(int64) :: place, code
    integer :: p, name
    call open_address(code)
    call write_reference(address)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(place)
    call write_closure(pointer)
    call add_plain(o_store, t_u64)
    call load_local(place, t_u64)
    if (is_linked) then
      p = interface_or(node(pointer)%symbol)
      if (.not. is_procedure_kind(p)) p = 0
      call note_pointer(p, name)
      call load_local(code, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call add_plain(o_if, t_u64)
      call add(o_procedure_address, t_none, name, 0_int64)
      call add_plain(o_else, t_none)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_end, t_none)
    else
      call load_local(code, t_u64)
    end if
    call add_plain(o_store, t_u64)
    call open_box_field(place, 8)
    if (is_linked) then
      call load_local(code, t_u64)
    else
      call add(o_constant, t_u64, 0, 0_int64)
    end if
    call add_plain(o_store, t_u64)
    if (is_packed(pointer)) then
      call open_address(code)
      call write_component_address(pointer)
      call add_plain(o_store, t_u64)
      call pack_closure(code, place)
    end if
  end subroutine write_c_procedure_pointer

  subroutine write_c_pointer(address, pointer, shape, lower)     ! c_f_pointer
    integer, intent(in) :: address, pointer, shape, lower
    integer(int64) :: box, bytes
    integer :: k, rank, before
    type(nest_record) :: nest
    call open_address(box)
    call write_box_address(pointer)
    call add_plain(o_store, t_u64)
    call load_local(box, t_u64)
    call write_reference(address)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    rank = node(pointer)%rank
    if (rank == 0) return
    before = prepared_count
    call prepare(shape)
    if (lower > 0) call prepare(lower)
    nest%rank = 1
    call reserve_local(8_int64, 8, nest%index)
    call open_address(bytes)
    call add(o_constant, t_i64, 0, bytes_of(node(pointer)%type))
    call add_plain(o_store, t_i64)
    nest%outer_index = index_place
    index_place = nest%index
    do k = 1, rank
      call set_local(nest%index, t_i64, int(k - 1, int64))
      call open_box_field(box, dimension_place(k, d_lower))
      if (lower > 0) call write_as(lower, t_i64)
      if (lower == 0) call add(o_constant, t_i64, 0, 1_int64)
      call add_plain(o_store, t_i64)
      call open_box_field(box, dimension_place(k, d_extent))
      call write_as(shape, t_i64)
      call add_plain(o_store, t_i64)
      call open_box_field(box, dimension_place(k, d_stride))
      call load_local(bytes, t_i64)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, bytes)
      call load_local(bytes, t_i64)
      call load_local(box, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    end do
    index_place = nest%outer_index
    call forget(before)
  end subroutine write_c_pointer

  ! ------ Pointers

  subroutine check_target(pointer, to)               ! has the length of the pointer. to: place of the address of its box
    integer, intent(in) :: pointer
    integer(int64), intent(in) :: to
    integer(int64) :: wanted, found
    if (types(node(pointer)%type)%length < 0) return
    if (.not. is_checked_for(node(pointer)%token, rule_bounds)) return
    call open_address(wanted)
    call add(o_constant, t_i64, 0, types(node(pointer)%type)%length + 0_int64)
    call add_plain(o_store, t_i64)
    call open_address(found)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_i64)
    call add_plain(o_store, t_i64)
    call check_lengths(wanted, found, node(pointer)%token, 'Unequal character lengths (', ') in pointer assignment')
  end subroutine check_target

  ! aside: place of an address in forall: the address of the pointer goes there, and what it gets behind it. -1: into the pointer
  recursive subroutine write_pointer_assignment(a, b, aside)
    integer, intent(in) :: a, b
    integer(int64), intent(in) :: aside
    integer(int64) :: to, stride, bounds
    integer :: pointer, bound, k
    logical :: is_class
    pointer = a
    bound = 0
    if (node(a)%kind /= e_name .and. node(a)%kind /= e_member) then
      pointer = node(a)%child
      bound = node(pointer)%next
    end if
    call open_address(to)
    if (is_packed(pointer)) then
      call write_component_address(pointer)
      call add_plain(o_store, t_u64)
      if (aside >= 0) call set_aside(aside, pointer, to)
      call store_packed(to, b)
      return
    else if (is_procedure_value(pointer)) then
      call write_closure(pointer)
      call add_plain(o_store, t_u64)
      if (aside >= 0) call set_aside(aside, pointer, to)
      call load_local(to, t_u64)
      call write_closure(b)
      call add(o_constant, t_u64, 0, closure_bytes)
      call add_plain(o_copy_memory, t_none)
      return
    end if
    call write_box_address(pointer)
    call add_plain(o_store, t_u64)
    if (aside >= 0) call set_aside(aside, pointer, to)
    call widen_box(short_box_of(pointer), to)
    is_class = types(node(pointer)%type)%is_class .or. types(node(pointer)%type)%base == b_any
    if (bound == 0) then
      call store_pointer(to, b, node(pointer)%rank, is_class)
      if (checks_bounds .and. types(node(pointer)%type)%base == b_character .and. .not. is_null(b)) call check_target(pointer, to)
      if (is_null(b)) call store_declared_type(to, node(pointer)%type, node(pointer)%rank)
      call store_own_length(to, pointer)
      call narrow_box(short_box_of(pointer), to)
      return
    end if
    if (node(part(bound, 2))%kind == e_empty) then   ! p(0:) => b
      call reserve_local(8_int64*node(pointer)%rank, 8, bounds)
      call save_bounds(bound, node(pointer)%rank, 1, bounds)
      call store_pointer(to, b, node(pointer)%rank, is_class)
      do k = 1, node(pointer)%rank
        call open_box_field(to, dimension_place(k, d_lower))
        call load_local(bounds + 8*(k - 1), t_i64)
        call add_plain(o_store, t_i64)
      end do
      return
    end if
    call remap_pointer(to, b, bound, node(pointer)%rank, is_class, stride)
    if (checks_bounds) call check_remapped(to, b, node(pointer)%rank)
  end subroutine write_pointer_assignment

  function bytes_of_pointer(pointer) result(bytes)
    integer, intent(in) :: pointer
    integer(int64) :: bytes
    bytes = closure_bytes
    if (is_packed(pointer)) bytes = 8
    if (.not. is_procedure_value(pointer)) &
      bytes = box_bytes(node(pointer)%rank, types(node(pointer)%type)%is_class .or. types(node(pointer)%type)%base == b_any)
    if (short_box_of(pointer) > 0) bytes = 8
  end function bytes_of_pointer

  subroutine set_aside(aside, pointer, to)           ! to: place of the address of the pointer, then of the one of its copy
    integer(int64), intent(in) :: aside, to
    integer, intent(in) :: pointer
    call load_local(aside, t_u64)
    call load_local(to, t_u64)
    call add_plain(o_store, t_u64)
    call load_local(aside, t_u64)
    call add_number(o_add, t_u64, 8_int64)
    call load_local(to, t_u64)
    call add(o_constant, t_u64, 0, bytes_of_pointer(pointer))
    call add_plain(o_copy_memory, t_none)
    call copy_local(to, aside, t_u64)
    call change_local(to, t_u64, o_add, 8_int64)
  end subroutine set_aside

  recursive subroutine point_twice(f, a)             ! a => b in forall: all targets are found before the first pointer changes
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: a
    integer(int64) :: memory, cursor, bytes
    integer :: pointer, round
    pointer = a
    if (node(a)%kind /= e_name .and. node(a)%kind /= e_member) pointer = node(a)%child
    bytes = 8 + bytes_of_pointer(pointer)
    call keep_all_masks(f)
    call take_for_all(f, bytes, .true., memory)
    call reserve_local(8_int64, 8, cursor)
    do round = 1, 2
      call copy_local(cursor, memory, t_u64)
      call open_indices(f, f%levels, .true.)
      if (round == 1) call write_pointer_assignment(a, (node(a)%next), cursor)
      if (round == 2) then
        call load_local(cursor, t_u64)
        call add_plain(o_load, t_u64)
        call load_local(cursor, t_u64)
        call add_number(o_add, t_u64, 8_int64)
        call add(o_constant, t_u64, 0, bytes - 8)
        call add_plain(o_copy_memory, t_none)
      end if
      call change_local(cursor, t_u64, o_add, bytes)
      call close_indices(f, f%levels, .true.)
    end do
  end subroutine point_twice

  recursive subroutine keep_all_masks(f)             ! a mask can depend on what the statement changes
    type(forall_record), intent(inout) :: f
    integer(int64) :: masks
    integer :: k, levels
    levels = f%levels
    do k = 1, levels
      if (mask_of(f%header(k)) == 0 .or. f%masks(k) >= 0) cycle
      f%levels = k
      call keep_masks(f, masks)
      f%masks(k) = masks
      f%kept_at(k) = levels
    end do
    f%levels = levels
  end subroutine keep_all_masks

  subroutine store_own_length(to, pointer)           ! character(len=n), pointer :: p keeps n, whatever its target has
    integer(int64), intent(in) :: to
    integer, intent(in) :: pointer
    integer :: s
    if (node(pointer)%kind /= e_name .or. types(node(pointer)%type)%base /= b_character) return
    s = node(pointer)%symbol
    if (types(symbol(s)%type)%length >= 0 .or. symbol(s)%length <= 0 .or. object(s)%length < 0) return
    call open_box_field(to, d_length)
    call write_symbol_length(s)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
  end subroutine store_own_length

  subroutine check_remapped(to, b, rank)             ! the target has all elements
    integer(int64), intent(in) :: to
    integer, intent(in) :: b, rank
    integer(int64) :: wanted, given, box
    call open_address(box)
    call write_box(b, .false.)
    call add_plain(o_store, t_u64)
    call open_value(wanted, t_i64)
    call write_box_count(to, rank)
    call add_plain(o_store, t_i64)
    call open_value(given, t_i64)
    call write_box_count(box, (node(b)%rank))
    call add_plain(o_store, t_i64)
    call load_local(given, t_i64)
    call load_local(wanted, t_i64)
    call add_plain(o_less, t_i64)
    call open_block(o_if)
    call open_report(node(b)%token)
    call add_report('Target of rank remapping is too small (')
    call add_marked_number(1)
    call add_report(' < ')
    call add_marked_number(2)
    call add_report(')')
    call stop_with_numbers(given, wanted)
    call close_block()
  end subroutine check_remapped

  recursive subroutine save_bounds(first, count, side, place)    ! they can ask for the bounds that the pointer still has
    integer, intent(in) :: first, count, side        ! side: 1 for the lower ones, 2 for the upper ones
    integer(int64), intent(in) :: place
    integer :: bound, k
    bound = first
    do k = 1, count
      call add(o_local, t_none, 0, place + 8*(k - 1))
      call write_as(part(bound, side), t_i64)
      call add_plain(o_store, t_i64)
      bound = node(bound)%next
    end do
  end subroutine save_bounds

  recursive subroutine remap_pointer(to, b, first, rank, is_class, stride) ! p(1:2, 1:3) => b
    integer(int64), intent(in) :: to
    integer, intent(in) :: b, first, rank
    logical, intent(in) :: is_class
    integer(int64), intent(out) :: stride
    integer(int64) :: box, lower, upper
    integer :: k
    call reserve_local(8_int64*rank, 8, lower)
    call reserve_local(8_int64*rank, 8, upper)
    call save_bounds(first, rank, 1, lower)
    call save_bounds(first, rank, 2, upper)
    call open_address(box)
    call write_box(b, is_class)
    call add_plain(o_store, t_u64)
    if (is_class) call copy_type(to, box, rank, node(b)%rank)
    call open_address(stride)
    call load_local(box, t_u64)
    call load_box_field(dimension_place(1, d_stride), t_i64)
    call add_plain(o_store, t_i64)
    call load_local(to, t_u64)
    call load_local(box, t_u64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call open_box_field(to, d_length)
    call load_local(box, t_u64)
    call load_box_field(d_length, t_i64)
    call add_plain(o_store, t_i64)
    do k = 1, rank
      call open_box_field(to, dimension_place(k, d_lower))
      call load_local(lower + 8*(k - 1), t_i64)
      call add_plain(o_store, t_i64)
      call open_box_field(to, dimension_place(k, d_extent))
      call load_local(upper + 8*(k - 1), t_i64)
      call load_local(lower + 8*(k - 1), t_i64)
      call add_plain(o_subtract, t_i64)
      call add_number(o_add, t_i64, 1_int64)
      call add_plain(o_store, t_i64)
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_number(o_less, t_i64, 0_int64)
      call open_block(o_if)
      call open_box_field(to, dimension_place(k, d_extent))
      call add(o_constant, t_i64, 0, 0_int64)
      call add_plain(o_store, t_i64)
      call close_block()
      call open_box_field(to, dimension_place(k, d_stride))
      call load_local(stride, t_i64)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, stride)
      call load_local(stride, t_i64)
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    end do
  end subroutine remap_pointer

  subroutine copy_type(to, box, rank, given)         ! the table and the type for C, with the rank of the pointer
    integer(int64), intent(in) :: to, box
    integer, intent(in) :: rank, given
    call open_box_field(to, dimension_place(rank + 1, 0))
    call load_local(box, t_u64)
    if (given < 0) then                              ! only the box knows its rank
      call load_local(box, t_u64)
      call add_box_end()
      call add_plain(o_load, t_u64)
    else
      call load_box_field(dimension_place(given + 1, 0), t_u64)
    end if
    call add_plain(o_store, t_u64)
    call open_box_field(to, d_version)
    call load_local(box, t_u64)
    call load_box_field(d_version, t_i64)
    if (given >= 0) call add_number(o_add, t_i64, ishft(int(rank - given, int64), 32))
    call add_plain(o_store, t_i64)
    if (given >= 0) return
    call open_box_field(to, d_rank)
    call add(o_constant, t_i8, 0, int(rank, int64))
    call add_plain(o_store, t_i8)
  end subroutine copy_type

  subroutine nullify_pointer(n)
    integer, intent(in) :: n
    integer(int64) :: to
    if (is_packed(n)) then
      call write_component_address(n)
    else if (is_procedure_value(n)) then
      call write_closure(n)
    else
      call open_address(to)
      call write_box_address(n)
      call add_plain(o_store, t_u64)
      call store_declared_type(to, node(n)%type, node(n)%rank)
      call load_local(to, t_u64)
    end if
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
  end subroutine nullify_pointer

  ! that a class pointer has without a target, and the length 0 of a text, so that an assignment writes nothing.
  ! to: place of the address of the box
  subroutine store_declared_type(to, type, rank)
    integer(int64), intent(in) :: to
    integer, intent(in) :: type, rank
    integer :: name
    if (types(type)%base == b_character .and. types(type)%length == l_deferred) then
      call open_box_field(to, d_length)
      call add(o_constant, t_i64, 0, 0_int64)
      call add_plain(o_store, t_i64)
    end if
    if (rank < 0) return
    if (types(type)%base == b_any) then              ! class(*) has no type then
      call open_box_field(to, dimension_place(rank + 1, 0))
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
    end if
    if (.not. types(type)%is_class .or. types(type)%base /= b_derived) return
    call request_type(r_table, type, name)
    call open_box_field(to, dimension_place(rank + 1, 0))
    call add(o_address, t_none, name, 0_int64)
    call add_plain(o_store, t_u64)
  end subroutine store_declared_type

  ! ------ allocate and deallocate

  function option(n, kind, name) result(value)       ! stat = value, 0: not given
    integer, intent(in) :: n, kind, name
    integer :: value, child
    value = 0
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == kind) then
        if (token(node(child)%token)%value == name) value = node(child)%child
      end if
      child = node(child)%next
    end do
  end function option

  subroutine write_allocations(n)
    integer, intent(in) :: n
    integer :: child, spec, status, source, mold, before, first
    integer(int64) :: bounds, box, place
    before = prepared_count
    child = node(n)%child
    spec = 0
    if (node(child)%kind /= r_allocation .and. node(child)%kind /= r_alloc_opt) spec = child
    status = option(n, r_alloc_opt, w_stat)
    source = option(n, r_alloc_opt, w_source)
    mold = option(n, r_alloc_opt, w_mold)
    if (status > 0) call set_status(status)
    first = source
    if (first == 0) first = mold
    bounds = -1
    if (first > 0) then
      call save_subscripts(first)
      if (node(first)%rank > 0) call store_source_bounds(first, bounds)
    end if
    if (source > 0) call prepare(source)
    if (mold > 0) then
      if (node(mold)%kind == e_call .and. node(mold)%rank > 0 .and. .not. types(node(mold)%type)%is_class) then
        call reserve_local(box_bytes(node(mold)%rank, .true.), 8, box)
        call store_temporary(mold, box)              ! an elemental function is called for each element
        call open_address(place)
        call add(o_local, t_none, 0, box)
        call add_plain(o_store, t_u64)
        call set_prepared(mold, p_box, place)
      end if
      if (node(mold)%rank > 0 .or. types(node(mold)%type)%base == b_character .or. node(mold)%kind == e_call) call prepare(mold)
    end if
    if (spec > 0) then                               ! a length is calculated once for all objects
      if (types(node(spec)%type)%base == b_character .and. types(node(spec)%type)%length < 0 .and. node(spec)%symbol > 0) &
        call prepare(node(spec)%symbol)
    end if
    call open_block(o_block)
    do while (child > 0)
      if (node(child)%kind == r_allocation) call write_allocation(node(child)%child, spec, status, &
        option(n, r_alloc_opt, w_errmsg), source, mold, bounds)
      child = node(child)%next
    end do
    call close_block()
    call forget(before)
    placements = 0
  end subroutine write_allocations

  subroutine place_allocated(a, to)                  ! as the directives allocate in front of the statement say
    integer, intent(in) :: a
    integer(int64), intent(in) :: to
    integer :: i, item, alignment, allocator
    logical :: is_meant
    do i = 1, placements
      alignment = node(placement(i))%child
      allocator = node(alignment)%next
      item = node(allocator)%next
      is_meant = item == 0
      do while (item > 0)
        if (node(item)%symbol == node(a)%symbol) is_meant = .true.
        item = node(item)%next
      end do
      if (.not. is_meant) cycle
      call open_placement(alignment, allocator)
      call load_local(to, t_u64)
      call add(o_call, t_none, n_place_box, 3_int64)
      call note_placed((node(a)%symbol))
    end do
  end subroutine place_allocated

  ! If the value on the stack is 1. status: variable for stat, text: for errmsg, 0: none
  subroutine store_source_bounds(a, bounds)           ! bounds: place of the one for the first dimension
    integer, intent(in) :: a
    integer(int64), intent(out) :: bounds
    integer(int64) :: box
    integer :: k
    call reserve_local(8_int64*node(a)%rank, 8, bounds)
    call open_bounds(a, box)
    do k = 1, node(a)%rank
      call add(o_local, t_none, 0, bounds + 8*(k - 1))
      call write_bound(a, box, k, i_lbound)          ! 1 for the result of a function (9.7.1.2 of Fortran 2023)
      call add_plain(o_store, t_i64)
    end do
  end subroutine store_source_bounds

  subroutine fail_or_set(status, text, number, message)
    integer, intent(in) :: status, text
    integer(int64), intent(in) :: number
    character(len=*), intent(in) :: message
    integer :: name
    if (status == 0) then
      call fail_if(message)
      return
    end if
    call open_block(o_if)
    call write_address(status)
    call add(o_constant, ir_type(node(status)%type), 0, number)
    call add_plain(o_store, ir_type(node(status)%type))
    if (text > 0) then
      call write_message(message, name)
      call add(o_constant, t_i32, 0, 1_int64)
      call add(o_address, t_none, name, 0_int64)
      call add(o_constant, t_i32, 0, int(len(message), int64))
      call write_text_address(text)
      call write_length(text)
      call add(o_call, t_none, n_assign, 5_int64)
    end if
    call branch(depth - 1, .false.)
    call close_block()
  end subroutine fail_or_set

  subroutine write_allocation(n, spec, status, text, source, mold, bounds)         ! a(2, 0:3)
    integer, intent(in) :: n, spec, status, text, source, mold
    integer(int64), intent(in) :: bounds             ! those of the source, -1: none
    integer(int64) :: to, lower, length
    integer :: a, size, k, rank, shape, type, name, images
    logical :: is_class
    type(nest_record) :: nest
    a = n
    images = 0
    if (node(a)%kind == e_images) then
      a = node(a)%child
      images = node(a)%next
    end if
    size = 0
    if (node(a)%kind /= e_name .and. node(a)%kind /= e_member) then
      a = node(a)%child
      size = node(a)%next
    end if
    rank = node(a)%rank
    type = node(a)%type
    is_class = types(type)%is_class .or. types(type)%base == b_any
    call open_address(to)
    call write_box_address(a)
    call add_plain(o_store, t_u64)
    call widen_box(short_box_of(a), to)
    if (symbol(node(a)%symbol)%is_allocatable) then
      call load_local(to, t_u64)
      call load_box_field(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      if (status == 0) then
        call open_block(o_if)
        call open_report(node(a)%token)
        call add_report('Attempting to allocate already allocated variable ''')
        call add_designator(a)
        call add_report('''')
        call stop_without_numbers()
        call close_block()
      else
        call fail_or_set(status, text, 5014_int64, 'Attempt to allocate an allocated object')
      end if
    end if
    ! the shape
    shape = source
    if (shape == 0) shape = mold
    call reserve_local(8_int64*max(rank, 1), 8, lower)
    nest%rank = rank
    nest%outer_index = index_place
    if (size == 0 .and. rank > 0) then
      call open_extents(shape, rank, nest)
      do k = 1, rank
        if (bounds < 0) call set_local(lower + 8*(k - 1), t_i64, 1_int64)
        if (bounds >= 0) call copy_local(lower + 8*(k - 1), bounds + 8*(k - 1), t_i64)
      end do
    else
      call reserve_local(8_int64*max(rank, 1), 8, nest%extent)
      call reserve_local(8_int64*max(rank, 1), 8, nest%index)
      do k = 1, rank
        call store_size(size, lower + 8*(k - 1), nest%extent + 8*(k - 1))
        size = node(size)%next
      end do
    end if
    ! the bytes of an element
    call open_address(length)
    if (spec > 0) then
      type = node(spec)%type
      if (types(type)%base == b_character .and. types(type)%length < 0) then
        if (node(spec)%symbol > 0) then
          call write_as(node(spec)%symbol, t_i64)
          call scale_length(type, t_i64)
        else                                         ! *: as declared
          call load_local(to, t_u64)
          call load_box_field(d_length, t_i64)
        end if
      else
        call add(o_constant, t_i64, 0, bytes_of(type))
      end if
    else if (shape > 0 .and. (is_class .or. types(type)%length < 0 .and. symbol(node(a)%symbol)%length == 0)) then
      call write_element_bytes(shape)
    else if (types(type)%base == b_character .and. types(type)%length < 0) then
      call load_local(to, t_u64)
      call load_box_field(d_length, t_i64)
    else
      call add(o_constant, t_i64, 0, bytes_of(type))
    end if
    call add_plain(o_store, t_i64)
    if (checks_bounds .and. spec == 0 .and. shape > 0) call check_source(a, shape, nest%extent, length)
    call make_box(to, length, rank, lower, nest%extent)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    if (status == 0) call fail_if('Allocation would exceed memory limit')
    if (status > 0) call fail_or_set(status, text, 5020_int64, 'Insufficient virtual memory')
    call place_allocated(a, to)
    if (is_class) then
      call open_box_field(to, dimension_place(rank + 1, 0))
      if (spec == 0 .and. shape > 0) then
        call write_dynamic_table(shape)
      else
        if (types(type)%base == b_any) call reject(node(a)%token, 'needs a type')
        call request_type(r_table, type, name)
        call add(o_address, t_none, name, 0_int64)
      end if
      call add_plain(o_store, t_u64)
    end if
    if (images > 0) call store_cobounds(to, rank, images)
    if (source > 0) then
      call fill_from_source(to, type, length, source, nest, is_class)
    else
      call fill_new_objects(a, to, type, spec, spec == 0 .and. shape > 0 .and. is_class)
    end if
    call narrow_box(short_box_of(a), to)
  end subroutine write_allocation

  ! The box gets its shape here and not in the runtime library, so its values are known behind it. All arguments are places
  subroutine make_box(to, length, rank, lower, extent)
    integer(int64), intent(in) :: to, length, lower, extent
    integer, intent(in) :: rank
    integer(int64) :: bytes
    integer :: k
    call load_local(length, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(length, t_i64, 0_int64)
    call close_block()
    call open_box_field(to, d_length)
    call load_local(length, t_i64)
    call add_plain(o_store, t_i64)
    call open_box_field(to, d_version)
    call add(o_constant, t_i32, 0, 1_int64)
    call add_plain(o_store, t_i32)
    call open_box_field(to, d_rank)
    call add(o_constant, t_i32, 0, int(rank, int64))
    call add_plain(o_store, t_i8)
    call open_address(bytes)
    call load_local(length, t_i64)
    call add_plain(o_store, t_i64)
    do k = 1, rank
      call store_dimension(to, k, d_lower, lower + 8*(k - 1))
      call store_dimension(to, k, d_extent, extent + 8*(k - 1))
      call store_dimension(to, k, d_stride, bytes)
      call add(o_local, t_none, 0, bytes)
      call load_local(bytes, t_i64)
      call load_local(extent + 8*(k - 1), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    end do
    call open_box_field(to, d_address)
    call load_local(length, t_i64)
    call add(o_convert, t_f64, t_i64, 0_int64)
    do k = 1, rank
      call load_local(extent + 8*(k - 1), t_i64)
      call add(o_convert, t_f64, t_i64, 0_int64)
      call add_plain(o_multiply, t_f64)
    end do
    call load_local(bytes, t_i64)
    call add(o_call, t_i64, n_new_memory, 2_int64)
    call add_plain(o_store, t_u64)
  end subroutine make_box

  subroutine store_dimension(to, k, part_of_it, from)
    integer(int64), intent(in) :: to, from
    integer, intent(in) :: k, part_of_it
    call open_box_field(to, dimension_place(k, part_of_it))
    call load_local(from, t_i64)
    call add_plain(o_store, t_i64)
  end subroutine store_dimension

  ! [2:4, 0:*]: the program has one image, so the last upper bound is the lower one
  subroutine store_cobounds(to, rank, first)         ! to: place of the address of the box
    integer(int64), intent(in) :: to
    integer, intent(in) :: rank, first
    integer(int64) :: place, lower
    integer :: n, last, k
    n = first
    k = 0
    do while (n > 0)
      k = k + 1
      place = cobound_place(rank, k)
      last = n
      call open_address(lower)
      if (node(n)%kind == e_section) then
        last = part(n, 2)
        call write_as(part(n, 1), t_i64)
      else
        call add(o_constant, t_i64, 0, 1_int64)
      end if
      call add_plain(o_store, t_i64)
      call load_local(to, t_u64)
      call add_offset(place)
      call load_local(lower, t_i64)
      call add_plain(o_store, t_i64)
      call load_local(to, t_u64)
      call add_offset(place + 8)
      if (node(last)%kind == e_alternate) call load_local(lower, t_i64)
      if (node(last)%kind /= e_alternate) call write_as(last, t_i64)
      call add_plain(o_store, t_i64)
      n = node(n)%next
    end do
  end subroutine store_cobounds

  subroutine store_size(n, lower, extent)            ! 5 or 0:4
    integer, intent(in) :: n
    integer(int64), intent(in) :: lower, extent
    integer :: last
    last = n
    call add(o_local, t_none, 0, lower)
    if (node(n)%kind == e_section) then
      last = part(n, 2)
      call write_as(part(n, 1), t_i64)
    else
      call add(o_constant, t_i64, 0, 1_int64)
    end if
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, extent)
    call write_as(last, t_i64)
    call load_local(lower, t_i64)
    call add_plain(o_subtract, t_i64)
    call add_number(o_add, t_i64, 1_int64)
    call add_plain(o_store, t_i64)
    call load_local(extent, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(extent, t_i64, 0_int64)
    call close_block()
  end subroutine store_size

  subroutine fill_from_source(to, type, length, source, nest, is_class)
    integer(int64), intent(in) :: to, length
    integer, intent(in) :: type, source
    type(nest_record), intent(in) :: nest
    logical, intent(in) :: is_class
    integer(int64) :: cursor, bytes
    integer :: value_type
    call open_first_element(to, cursor)
    if (types(node(source)%type)%is_class .and. is_class) then
      call copy_dynamic(to, source, nest)
      return
    end if
    value_type = type
    if (is_class) value_type = node(source)%type
    bytes = constant_length(value_type)
    if (types(value_type)%base == b_character .and. types(value_type)%length < 0) bytes = local_length(length)
    call open_loops(nest)
    call store_value(cursor, value_type, bytes, source, .true.)
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(length, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
    call close_nest(nest)
  end subroutine fill_from_source

  subroutine copy_dynamic(to, source, nest)          ! objects of a class
    integer(int64), intent(in) :: to
    integer, intent(in) :: source
    type(nest_record), intent(in) :: nest
    integer(int64) :: box, table, memory, from
    call open_address(box)
    call write_box(source, .true.)
    call add_plain(o_store, t_u64)
    call open_address(table)
    call write_table(source)
    call add_plain(o_store, t_u64)
    call open_first_element(to, memory)
    if (node(source)%rank == nest%rank) then
      call copy_class(memory, box, table, nest%rank)
      return
    end if
    call open_address(from)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_loops(nest)
    call copy_class_object(memory, from, box, table)
    call close_nest(nest)
  end subroutine copy_dynamic

  subroutine fill_new_objects(a, to, type, spec, is_dynamic)     ! with the initial values of the type
    integer, intent(in) :: a, type, spec
    integer(int64), intent(in) :: to
    logical, intent(in) :: is_dynamic                ! the table tells the type
    integer(int64) :: cursor, count, table, before
    integer :: lengths
    if (.not. is_dynamic .and. .not. has_start(type)) return
    lengths = spec
    before = object_address
    if (spec == 0) then
      lengths = symbol(node(a)%symbol)%length
      if (node(a)%kind == e_member) then             ! its declaration can have parameters of the object
        call open_address(object_address)
        call write_address(node(a)%child)
        call add_plain(o_store, t_u64)
      end if
    end if
    call open_first_element(to, cursor)
    call open_address(count)
    call write_box_count(to, node(a)%rank)
    call add_plain(o_store, t_i64)
    if (is_dynamic) then
      call open_address(table)
      call load_local(to, t_u64)
      call load_box_field(dimension_place(node(a)%rank + 1, 0), t_u64)
      call add_plain(o_store, t_u64)
    end if
    call open_counted_loop(count)
    if (is_dynamic) then
      call start_by_table(cursor, table, to)
    else
      call write_new_object(type, cursor, lengths)
    end if
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
    call close_counted_loop(count)
    object_address = before
  end subroutine fill_new_objects

  subroutine write_deallocations(n)
    integer, intent(in) :: n
    integer :: child, status
    integer(int64) :: to
    status = option(n, r_dealloc_opt, w_stat)
    if (status > 0) call set_status(status)
    call open_block(o_block)
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == r_allocate_object) then
        call open_address(to)
        call write_box_address(node(child)%child)
        call add_plain(o_store, t_u64)
        call widen_box(short_box_of(node(child)%child), to)
        call load_local(to, t_u64)
        call load_box_field(d_address, t_u64)
        call add_number(o_equal, t_u64, 0_int64)
        call fail_or_set(status, option(n, r_dealloc_opt, w_errmsg), 1_int64, 'Attempt to deallocate an unallocated object')
        call free_box(to, node(node(child)%child)%type, node(node(child)%child)%rank)
        call narrow_box(short_box_of(node(child)%child), to)
      end if
      child = node(child)%next
    end do
    call close_block()
  end subroutine write_deallocations

  ! ------ if

  recursive subroutine write_if_statement(condition)
    integer, intent(in) :: condition
    type(statement_record) :: around
    call open_statement(around)
    call write_condition(condition)
    call close_statement(around)
    call open_block(o_if)
    call write_statement(node(condition)%next)
    call close_block()
  end subroutine write_if_statement

  recursive subroutine write_if(first)               ! if-then-stmt, block, else-if-stmt, block, ...
    integer, intent(in) :: first
    integer :: n, open_ifs, name, last
    integer(int64) :: top
    type(statement_record) :: around
    open_ifs = 0
    n = first
    last = first
    do while (n > 0)
      select case (node(n)%kind)
      case (r_if_then_stmt, r_else_if_stmt)
        if (node(n)%kind == r_else_if_stmt) call add_plain(o_else, t_none)
        top = local_top
        name = construct_name(n)
        call open_statement(around)
        call write_condition(behind_name(n))
        call close_inside(around)
        call open_block(o_if)
        if (ends_place < 0) local_top = top
        open_ifs = open_ifs + 1
        if (n == first) call open_construct(n, name, depth, 0, 0)
        loop_ends(loops) = ends_place
      case (r_else_stmt)
        call add_plain(o_else, t_none)
      case (r_block)
        call write_statements(n)
      end select
      last = n
      n = node(n)%next
    end do
    do while (open_ifs > 0)
      call close_block()
      open_ifs = open_ifs - 1
    end do
    call write_label(last)                           ! also for jumps from outside, which gnu allows
    loops = loops - 1
  end subroutine write_if

  ! ------ Loops

  recursive subroutine write_loop(first)             ! nonlabel-do-stmt, block, end-do-stmt
    integer, intent(in) :: first
    integer :: control, variable, type, outer, number
    integer(int64) :: step, rest, change, begin
    logical :: is_known, checks_variable
    type(statement_record) :: around
    outer = depth
    control = child_of_kind(first, r_loop_control)
    variable = 0
    step = 1
    is_known = .true.
    if (control > 0) then
      if (child_of_kind(control, r_concurrent_header) > 0) then
        call write_concurrent(first, control)
        return
      end if
      variable = node(control)%child
      if (node(variable)%next == 0) variable = 0
    end if
    if (variable > 0) then
      call open_statement(around)
      type = ir_type(node(variable)%type)
      ! type in which the rounds are counted. Of real numbers Fortran 90 had loops too
      number = t_i64
      if (types(node(variable)%type)%base /= b_integer) then
        number = type
        is_known = .false.
      end if
      if (part(control, 4) > 0 .and. number == t_i64) call find_value(part(control, 4), step, is_known)
      if (is_known .and. step == 0 .and. .not. accepts_all) call reject(node(part(control, 4))%token, 'the step is 0')
      checks_variable = checks_loops
      if (checks_variable) checks_variable = is_checked_for(node(variable)%token, rule_loops)
      if (.not. is_known) then
        call open_value(change, number)
        if (part(control, 4) > 0) then
          call write_as(part(control, 4), number)
        else
          call add(o_constant, t_i64, 0, 1_int64)
          call convert(t_i64, number)
        end if
        call add_plain(o_store, number)
        if (checks_variable .and. number == t_i64) call check_step(variable, change)
      end if
      call open_value(begin, type)
      call write_as(part(control, 2), type)
      call add_plain(o_store, type)
      call open_address(rest)
      call write_as(part(control, 3), number)
      call load_local(begin, type)
      call convert(type, number)
      call add_plain(o_subtract, number)
      if (is_known) then
        call add_number(o_add, t_i64, step)
        if (step /= 1) call add_number(o_divide, t_i64, step)
      else if (type == t_i64) then
        call add_plain(o_store, t_i64)
        call add(o_local, t_none, 0, rest)
        call write_wide_rounds(rest, begin, change)
      else
        call load_local(change, number)
        call add_plain(o_add, number)
        if (number /= t_i64) then
          call load_local(change, number)
          call add_plain(o_divide, number)
          call convert(number, t_i64)
        end if
      end if
      call add_plain(o_store, t_i64)
      if (.not. is_known .and. type /= t_i64 .and. number == t_i64) call divide_by_step(rest, change)
      call write_address(variable)
      call load_local(begin, type)
      call add_plain(o_store, type)
      if (checks_variable .and. is_known .and. abs(step) == 1) call check_last_value(variable, type, begin, rest, step)
      call close_inside(around)
      call open_counted_loop(rest)
    else
      call open_block(o_block)
      call open_block(o_loop)
      if (control > 0) then
        call open_statement(around)
        call write_condition(node(control)%child)
        call add_number(o_equal, t_i32, 0_int64)
        call close_statement(around)
        call branch(outer + 1, .true.)
      end if
    end if
    call write_loop_body(first, outer + 1)
    if (variable > 0) then
      if (checks_variable) then
        call write_address(variable)
        call add_plain(o_load, type)
        call load_local(begin, type)
        call add_plain(o_not_equal, type)
        call report_if('Loop variable has been modified', variable)
      end if
      call write_address(variable)
      call write_address(variable)
      call add_plain(o_load, type)
      if (is_known) then
        call add_number(o_add, type, step)
      else
        call load_local(change, number)
        call convert(number, type)
        call add_plain(o_add, type)
      end if
      call add_plain(o_store, type)
      if (checks_variable) then
        call add(o_local, t_none, 0, begin)
        call write_address(variable)
        call add_plain(o_load, type)
        call add_plain(o_store, type)
      end if
      call close_counted_loop(rest)
    else
      call branch(outer + 2, .false.)
      call close_block()
      call close_block()
    end if
  end subroutine write_loop

  subroutine check_step(variable, change)
    integer, intent(in) :: variable
    integer(int64), intent(in) :: change
    call load_local(change, t_i64)
    call add_number(o_equal, t_i64, 0_int64)
    call report_if('DO step value is zero', variable)
  end subroutine check_step

  subroutine check_last_value(variable, type, begin, rest, step)           ! behind the largest integer there is no other
    integer, intent(in) :: variable, type
    integer(int64), intent(in) :: begin, rest, step
    integer(int64) :: largest
    largest = ishft(-1_int64, -1)
    if (type_bytes(type) < 8) largest = ishft(1_int64, int(8*type_bytes(type)) - 1) - 1
    call load_local(begin, type)
    call convert(type, t_i64)
    call load_local(rest, t_i64)
    call add_number(o_subtract, t_i64, 1_int64)
    if (step > 0) call add_plain(o_add, t_i64)
    if (step < 0) call add_plain(o_subtract, t_i64)
    if (step > 0) call add_number(o_equal, t_i64, largest)
    if (step < 0) call add_number(o_equal, t_i64, -1 - largest)
    call load_local(rest, t_i64)
    call add_number(o_greater, t_i64, 0_int64)
    call add_plain(o_and, t_i32)
    call report_if('Loop iterates infinitely', variable)
  end subroutine check_last_value

  subroutine report_if(message, n)                   ! if the value on the stack is 1
    character(len=*), intent(in) :: message
    integer, intent(in) :: n                         ! a node in the statement
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report(message)
    call stop_without_numbers()
    call close_block()
  end subroutine report_if

  ! i64, of a loop over integers with 8 bytes and a step that only the run knows. rest: the last value less the first one,
  ! that has the wrong sign if it needs 64 bits
  subroutine write_wide_rounds(rest, begin, change)
    integer(int64), intent(in) :: rest, begin, change
    call load_local(rest, t_i64)                     ! the last value
    call load_local(begin, t_i64)
    call add_plain(o_add, t_i64)
    call load_local(begin, t_i64)
    call add_plain(o_less, t_i64)
    call load_local(change, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call add_plain(o_not_equal, t_i32)
    call load_local(rest, t_i64)
    call add_number(o_not_equal, t_i64, 0_int64)
    call add_plain(o_and, t_i32)
    call add_plain(o_if, t_i64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_else, t_none)
    call load_local(change, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call add_plain(o_if, t_i64)
    call add(o_constant, t_u64, 0, 0_int64)
    call load_local(rest, t_u64)
    call add_plain(o_subtract, t_u64)
    call add(o_constant, t_u64, 0, 0_int64)
    call load_local(change, t_u64)
    call add_plain(o_subtract, t_u64)
    call add_plain(o_divide, t_u64)
    call add_plain(o_else, t_none)
    call load_local(rest, t_u64)
    call load_local(change, t_u64)
    call add_plain(o_divide, t_u64)
    call add_plain(o_end, t_none)
    call add_number(o_add, t_i64, 1_int64)
    call add_plain(o_end, t_none)
  end subroutine write_wide_rounds

  recursive subroutine write_loop_body(first, exit_depth)
    integer, intent(in) :: first, exit_depth
    integer :: n
    call open_block(o_block)
    call open_construct(first, construct_name(first), exit_depth, depth, 0)
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_block) then
        call write_statements(n)
      else if (node(n)%kind == r_end_do_stmt) then
        call write_label(n)
      else
        call write_statement(n)                      ! the last one of a loop with a label
      end if
      n = node(n)%next
    end do
    loops = loops - 1
    call close_block()
  end subroutine write_loop_body

  ! do concurrent (i = 1:n, j = 1:m, mask). Loops with much work are a region that threads share, all others run one round after the other
  recursive subroutine write_concurrent(first, control)
    integer, intent(in) :: first, control
    integer(int64) :: rest(20), step(20), limits, cursor, amount
    integer :: header, mask, exit_depth, shared
    header = child_of_kind(control, r_concurrent_header)
    shared = 0
    if (.not. is_in_rounds) call find_shared_loop(first, shared)
    call open_block(o_block)
    call open_block(o_block)
    exit_depth = depth
    cursor = -1
    if (shared > 0) then
      call keep_header(header, limits)
      call reserve_local(8_int64, 8, amount)
      call write_amount(header, limits, amount)
      call open_block(o_if)
      call start_rounds(first, shared, limits, amount)
      call branch(depth - 2, .false.)
      call close_block()
      call open_address(cursor)
      call add(o_local, t_none, 0, limits)
      call add_plain(o_store, t_u64)
    end if
    is_in_rounds = is_in_rounds .or. shared > 0
    call open_header(header, rest, step, mask, cursor, 0, control)
    call write_round(first, control, mask, exit_depth)
    call close_header(header, rest, step, 0)
    call close_localities(control, .true.)
    if (shared > 0) is_in_rounds = .false.
    call close_block()
    call close_block()
  end subroutine write_concurrent

  recursive subroutine write_round(first, control, mask, exit_depth)
    integer, intent(in) :: first, control, mask, exit_depth
    call open_localities(control, .false.)
    if (mask > 0) call write_condition(mask)
    if (mask > 0) call open_block(o_if)
    call write_loop_body(first, exit_depth)
    if (mask > 0) call close_block()
    call close_localities(control, .false.)
  end subroutine write_round

  recursive subroutine keep_header(header, limits)   ! limits: place of the first value, the step and the count of each loop
    integer, intent(in) :: header
    integer(int64), intent(out) :: limits
    integer(int64) :: first, step, count, place
    integer :: n
    type(statement_record) :: around
    call reserve_local(24_int64*controls_of(header), 8, limits)
    call open_statement(around)
    place = limits
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        call write_limits(n, first, step, count)
        call copy_local(place, first, t_i64)
        call copy_local(place + 8, step, t_i64)
        call copy_local(place + 16, count, t_i64)
        place = place + 24
      end if
      n = node(n)%next
    end do
    call close_inside(around)
  end subroutine keep_header

  function controls_of(header) result(count)
    integer, intent(in) :: header
    integer :: count, n
    count = 0
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) count = count + 1
      n = node(n)%next
    end do
  end function controls_of

  ! The operations of all rounds, by work of find_shared_loop. i32: they are worth a look at the clock
  subroutine write_amount(header, limits, amount)
    integer, intent(in) :: header
    integer(int64), intent(in) :: limits, amount
    integer(int64), parameter :: least = 100000
    integer :: k
    call add(o_local, t_none, 0, amount)
    call add(o_constant, t_i64, 0, work)
    do k = 1, controls_of(header)
      call load_local(limits + 24*(k - 1) + 16, t_i64)
      call add_plain(o_multiply, t_i64)
    end do
    call add_plain(o_store, t_i64)
    call load_local(amount, t_i64)
    call add_number(o_greater, t_i64, least)
  end subroutine write_amount

  subroutine start_rounds(first, shared, limits, amount)         ! the threads of a team run them
    integer, intent(in) :: first, shared
    integer(int64), intent(in) :: limits, amount
    integer :: name
    integer(int64) :: place
    call write_region_closure(name, place)
    call add_region(first, name)
    region_shared(regions) = shared
    region_limits(regions) = limits
    region_amount(regions) = amount
    call add(o_local, t_none, 0, place)
    call add(o_call, t_none, n_run_rounds, 1_int64)
  end subroutine start_rounds

  recursive subroutine write_shared_rounds(first, shared, outer, limits, amount)       ! what one thread does
    integer, intent(in) :: first, shared, outer
    integer(int64), intent(in) :: limits, amount
    type(loop_nest) :: nest
    integer(int64) :: rest(20), step(20), cursor, place, operations
    integer :: control, header, mask, k, n
    integer, allocatable :: list(:)
    control = child_of_kind(first, r_loop_control)
    header = child_of_kind(control, r_concurrent_header)
    call find_shared_loop(first, n)                  ! finds the variables once more
    allocate (list(3*owns + 1))
    call open_own_scalars(list)
    place = limits
    n = node(header)%child
    do while (n > 0)
      if (n == shared) exit
      if (node(n)%kind == r_concurrent_control) place = place + 24
      n = node(n)%next
    end do
    nest%count = 1
    nest%loop(1) = 0
    nest%variable(1) = node(node(shared)%child)%symbol
    call copy_from_outside(outer, place, nest%first(1))
    call copy_from_outside(outer, place + 8, nest%step(1))
    call set_known_step(shared, nest%step(1))
    call copy_from_outside(outer, place + 16, nest%total)
    nest%rounds(1) = nest%total
    call place_index(nest%variable(1))
    call copy_from_outside(outer, amount, operations)
    k = 0
    if (has_reduce(control)) k = 1
    call add(o_constant, t_i32, 0, int(k, int64))
    call load_local(operations, t_i64)
    call load_local(nest%total, t_i64)
    call add(o_call, t_none, n_begin_rounds, 3_int64)
    call open_parts(nest)
    call open_localities(control, .true.)
    call open_iterations(nest)
    call open_block(o_block)
    k = depth
    call set_loop_variables(nest)
    call open_address(cursor)
    call write_frame_place(outer, limits)
    call add_plain(o_store, t_u64)
    call open_header(header, rest, step, mask, cursor, shared, 0)
    is_in_rounds = .true.
    call write_round(first, control, mask, k)
    is_in_rounds = .false.
    call close_header(header, rest, step, shared)
    call close_block()
    call close_iterations(nest)
    if (has_reduce(control)) then                    ! one piece after the other, so that the result is the same each time
      call load_local(nest%share_first, t_i64)
      call add(o_call, t_none, n_begin_turn, 1_int64)
      call close_localities(control, .true.)
      call load_local(nest%share_last, t_i64)
      call add(o_call, t_none, n_end_turn, 1_int64)
    end if
    call close_parts(nest)
    call call_threads(n_end_loop)
    call close_own_scalars(list)
  end subroutine write_shared_rounds

  subroutine copy_from_outside(outer, place, copy)
    integer, intent(in) :: outer
    integer(int64), intent(in) :: place
    integer(int64), intent(out) :: copy
    call open_address(copy)
    call write_frame_place(outer, place)
    call add_plain(o_load, t_i64)
    call add_plain(o_store, t_i64)
  end subroutine copy_from_outside

  ! Scalars without a locality. Each thread has its own ones. Behind the loop a variable keeps its value unless an iteration has given it
  ! one. If several have, it has none (11.1.7.5), so the thread that is last can win. list: for each its symbol and two places
  subroutine open_own_scalars(list)
    integer, intent(inout) :: list(:)
    integer :: i, s, type
    integer(int64) :: before, place
    list(1) = owns
    do i = 1, owns
      s = own(i)
      type = bits_type(s)
      call open_address(before)
      call write_home(s)
      call add_plain(o_load, type)
      call add_plain(o_store, type)
      call open_address(place)
      call load_local(before, type)
      call add_plain(o_store, type)
      list(3*i - 1) = s
      list(3*i) = int(before)
      list(3*i + 1) = int(place)
    end do
    do i = 1, owns
      s = own(i)
      kept_object(i) = object(s)
      object(s)%home = h_local
      object(s)%unit = this_unit
      object(s)%place = list(3*i + 1)
    end do
  end subroutine open_own_scalars

  subroutine close_own_scalars(list)
    integer, intent(in) :: list(:)
    integer :: i, s, type
    if (list(1) == 0) return
    call call_threads(n_barrier)                     ! no thread reads the first values any more
    do i = 1, list(1)
      s = list(3*i - 1)
      type = bits_type(s)
      object(s) = kept_object(i)
      call load_local(int(list(3*i + 1), int64), type)
      call load_local(int(list(3*i), int64), type)
      call add_plain(o_not_equal, type)
      call open_block(o_if)
      call write_home(s)
      call load_local(int(list(3*i + 1), int64), type)
      call add_plain(o_store, type)
      call close_block()
    end do
  end subroutine close_own_scalars

  function bits_type(s) result(type)
    integer, intent(in) :: s
    integer :: type
    type = ir_type(symbol(s)%type)
    if (type == t_f64) type = t_i64
    if (type == t_f32) type = t_i32
  end function bits_type

  function has_reduce(control) result(answer)
    integer, intent(in) :: control
    logical :: answer
    integer :: locality
    answer = .false.
    if (child_of_kind(control, r_concurrent_locality) == 0) return
    locality = node(child_of_kind(control, r_concurrent_locality))%child
    do while (locality > 0)
      if (token(node(locality)%token)%value == w_reduce) answer = .true.
      locality = node(locality)%next
    end do
  end function has_reduce

  ! local (a) shared (b) reduce (+: c): variables of a round, or those of reduce, which belong to all rounds of a thread. shared only
  ! gives a name
  recursive subroutine open_localities(control, is_reduce)
    integer, intent(in) :: control
    logical, intent(in) :: is_reduce
    integer :: locality, child, s, outside
    if (child_of_kind(control, r_concurrent_locality) == 0) return
    locality = node(child_of_kind(control, r_concurrent_locality))%child
    do while (locality > 0)
      child = node(locality)%child
      do while (child > 0)
        s = 0
        if (node(child)%kind == 0) s = node(child)%symbol
        if (s > 0) then                              ! shared
          outside = find_outward(scope(symbol(s)%scope)%outer, symbol(s)%name)
          object(s) = object(outside)
          if (object(s)%same_as == 0) object(s)%same_as = outside
        end if
        child = node(child)%next
      end do
      if ((token(node(locality)%token)%value == w_reduce) .eqv. is_reduce) call open_privates(locality)
      locality = node(locality)%next
    end do
  end subroutine open_localities

  recursive subroutine close_localities(control, is_reduce)
    integer, intent(in) :: control
    logical, intent(in) :: is_reduce
    integer :: locality
    if (child_of_kind(control, r_concurrent_locality) == 0) return
    locality = node(child_of_kind(control, r_concurrent_locality))%child
    do while (locality > 0)
      if ((token(node(locality)%token)%value == w_reduce) .eqv. is_reduce) call close_privates(locality, -1_int64)
      locality = node(locality)%next
    end do
  end subroutine close_localities

  ! The loops of (i = 1:n, j = 1:m:2, mask). kept: place of the address of their limits, -1: they are calculated
  ! apart: a loop that stands around them already, 0: none. control: of do concurrent, whose reduce begins in front of the loops, or 0.
  ! The last loop is the outer one, as neighbours in memory differ in the first subscript
  recursive subroutine open_header(header, rest, step, mask, kept, apart, control)
    integer, intent(in) :: header, apart, control
    integer(int64), intent(in) :: kept
    integer(int64), intent(inout) :: rest(:), step(:)
    integer, intent(out) :: mask
    integer :: n, k, s, type
    integer(int64) :: first(20), count(20)
    logical :: is_outer
    type(statement_record) :: around
    call open_statement(around)
    mask = 0
    k = 0
    n = node(header)%child
    do while (n > 0)                                 ! all limits before the first round
      if (node(n)%kind == r_concurrent_control) then
        k = k + 1
        if (kept >= 0) then
          call load_limit(kept, first(k))
          call load_limit(kept, step(k))
          call set_known_step(n, step(k))
          call load_limit(kept, count(k))
        else
          call write_limits(n, first(k), step(k), count(k))
        end if
      else if (node(n)%kind > 3000) then
        mask = n
      end if
      n = node(n)%next
    end do
    call close_inside(around)
    if (control > 0) call open_localities(control, .true.)
    is_outer = .true.
    do k = controls_of(header), 1, -1
      n = control_at(header, k)
      if (n == apart) cycle
      s = node(node(n)%child)%symbol
      type = ir_type(symbol(s)%type)
      call place_index(s)
      call reserve_local(8_int64, 8, rest(k))
      call copy_local(rest(k), count(k), t_i64)
      if (is_outer) call stop_if_empty(rest(k), count, k - 1)
      is_outer = .false.
      call write_home(s)
      call load_local(first(k), t_i64)
      call convert(t_i64, type)
      call add_plain(o_store, type)
      call open_counted_loop(rest(k))
    end do
  end subroutine open_header

  subroutine stop_if_empty(rest, count, loops_within)          ! no round if a loop within this one has none
    integer(int64), intent(in) :: rest, count(:)
    integer, intent(in) :: loops_within
    integer :: k
    if (loops_within < 1) return
    do k = 1, loops_within
      call load_local(count(k), t_i64)
      call add_number(o_less_equal, t_i64, 0_int64)
      if (k > 1) call add_plain(o_or, t_i32)
    end do
    call open_block(o_if)
    call set_local(rest, t_i64, 0_int64)
    call close_block()
  end subroutine stop_if_empty

  subroutine set_known_step(control, step)           ! that the optimiser sees it
    integer, intent(in) :: control
    integer(int64), intent(in) :: step
    integer :: n
    integer(int64) :: value
    logical :: is_known
    n = node(node(node(control)%child)%next)%next
    is_known = node(n)%next == 0
    value = 1
    if (.not. is_known) call find_value((node(node(n)%next)%child), value, is_known)
    if (is_known) call set_local(step, t_i64, value)
  end subroutine set_known_step

  subroutine place_index(s)
    integer, intent(in) :: s
    object(s)%home = h_local
    object(s)%unit = this_unit
    call reserve_local(16_int64, 8, object(s)%place)
  end subroutine place_index

  function control_at(header, k) result(n)
    integer, intent(in) :: header, k
    integer :: n, count
    count = 0
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) count = count + 1
      if (count == k) return
      n = node(n)%next
    end do
  end function control_at

  subroutine load_limit(cursor, place)               ! and goes on to the next one
    integer(int64), intent(in) :: cursor
    integer(int64), intent(out) :: place
    call open_address(place)
    call load_local(cursor, t_u64)
    call add_plain(o_load, t_i64)
    call add_plain(o_store, t_i64)
    call change_local(cursor, t_u64, o_add, 8_int64)
  end subroutine load_limit

  subroutine write_limits(control, first, step, count)           ! of i = 1:n:2
    integer, intent(in) :: control
    integer(int64), intent(out) :: first, step, count
    integer :: i
    i = node(node(control)%child)%next
    call open_address(first)
    call write_as(node(i)%child, t_i64)
    call add_plain(o_store, t_i64)
    call open_address(step)
    if (node(node(i)%next)%next > 0) call write_as(node(node(node(i)%next)%next)%child, t_i64)
    if (node(node(i)%next)%next == 0) call add(o_constant, t_i64, 0, 1_int64)
    call add_plain(o_store, t_i64)
    call open_address(count)
    call write_as(node(node(i)%next)%child, t_i64)
    call load_local(first, t_i64)
    call add_plain(o_subtract, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_add, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_divide, t_i64)
    call add_plain(o_store, t_i64)
  end subroutine write_limits

  subroutine close_header(header, rest, step, apart)
    integer, intent(in) :: header, apart
    integer(int64), intent(in) :: rest(:), step(:)
    integer :: k, n, s, type
    do k = 1, controls_of(header)
      n = control_at(header, k)
      if (n == apart) cycle
      s = node(node(n)%child)%symbol
      type = ir_type(symbol(s)%type)
      call write_home(s)
      call write_home(s)
      call add_plain(o_load, type)
      call load_local(step(k), t_i64)
      call convert(t_i64, type)
      call add_plain(o_add, type)
      call add_plain(o_store, type)
      call close_counted_loop(rest(k))
    end do
  end subroutine close_header

  ! forall: a statement is done for all indices before the next one begins, also for those of the foralls around it. A mask is
  ! calculated once if a statement changes it
  recursive subroutine write_forall(header, first)
    integer, intent(in) :: header, first
    type(forall_record) :: f
    integer :: before
    before = prepared_count
    call prepare_limits(header, first)
    f%levels = 0
    call write_forall_in(f, header, first)
    call forget(before)
  end subroutine write_forall

  recursive subroutine prepare_limits(header, first) ! a statement can change what the next one needs, and so can a function
    integer, intent(in) :: header, first
    integer :: n, i, value, copy
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        i = node(node(n)%child)%next
        do while (i > 0)
          value = node(i)%child
          if (node(value)%kind == e_name) then
            if (is_changed_in(value, first)) then    ! (n) is a value of its own
              call new_node(e_parentheses, (node(value)%token), copy)
              node(copy)%child = value
              node(copy)%last = value
              node(copy)%type = node(value)%type
              node(copy)%rank = 0
              node(i)%child = copy
            end if
            value = node(i)%child
          end if
          if (node(value)%kind /= e_name .and. node(value)%child > 0) call prepare(value)
          i = node(i)%next
        end do
      end if
      n = node(n)%next
    end do
  end subroutine prepare_limits

  recursive subroutine write_forall_in(f, header, first)
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: header, first
    integer(int64) :: masks
    integer :: n, a, inner, k
    if (f%levels == forall_limit) call reject(node(header)%token, 'too many constructs inside each other')
    f%levels = f%levels + 1
    f%header(f%levels) = header
    f%masks(f%levels) = -1
    f%limits(f%levels) = -1
    if (f%levels > 1) then
      if (changes_limits(header, first)) call keep_limits(f)
    end if
    if (mask_of(header) > 0) then
      if (is_changed_in(mask_of(header), first)) then
        call keep_masks(f, masks)
        f%masks(f%levels) = masks
        f%kept_at(f%levels) = f%levels
      end if
    end if
    n = first
    do while (n > 0)
      inner = node(n)%child
      select case (node(n)%kind)
      case (r_end_forall_stmt)
      case (r_forall_stmt)
        call write_forall_in(f, inner, (node(inner)%next))
      case (r_forall_construct)
        call write_forall_in(f, child_of_kind(inner, r_concurrent_header), (node(inner)%next))
      case (r_assignment_stmt)
        a = inner
        if (node(n)%symbol == 0 .and. (depends_on(node(a)%next, a) .or. has_own_index(a))) then
          call write_forall_twice(f, a, -1_int64)
        else
          call write_for_all(f, n)
        end if
      case (r_pointer_assignment_stmt)
        if (depends_on((node(inner)%next), inner) .or. has_own_index(inner)) then
          call point_twice(f, inner)
        else
          call write_for_all(f, n)
        end if
      case (r_where_stmt, r_where_construct)
        if (needs_own_values(n, n)) then
          call write_where_for_all(f, n, -1_int64)
        else
          call write_for_all(f, n)
        end if
      case default
        call write_for_all(f, n)
      end select
      n = node(n)%next
    end do
    do k = 1, f%levels - 1                           ! the foralls around it calculate their masks again
      if (f%masks(k) >= 0 .and. f%kept_at(k) == f%levels) f%masks(k) = -1
    end do
    f%levels = f%levels - 1
  end subroutine write_forall_in

  ! Does an assignment in the where statement change what one of its expressions reads, perhaps for another index of forall?
  recursive function needs_own_values(where_node, n) result(answer)
    integer, intent(in) :: where_node, n
    logical :: answer
    integer :: child
    answer = .false.
    child = node(n)%child
    if (node(n)%kind == r_where_stmt) child = node(child)%next
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind == r_elsewhere_stmt .or. node(child)%kind == r_masked_elsewhere_stmt) then
        answer = .not. has_procedure(where_node)     ! two parts can change the same element for different indices
      else if (node(child)%kind == r_where_stmt .or. node(child)%kind == r_where_construct) then
        answer = needs_own_values(where_node, child)
      else if (node(child)%kind == r_assignment_stmt) then
        if (node(child)%symbol == 0) answer = is_read_in(where_node, (node(child)%child))
      end if
      child = node(child)%next
    end do
  end function needs_own_values

  recursive function has_procedure(n) result(answer) ! an assignment in the where statement calls one
    integer, intent(in) :: n
    logical :: answer
    integer :: child
    answer = .false.
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind == r_assignment_stmt) answer = node(child)%symbol > 0
      if (node(child)%kind == r_where_stmt .or. node(child)%kind == r_where_construct) answer = has_procedure(child)
      child = node(child)%next
    end do
  end function has_procedure

  recursive function is_read_in(n, a) result(answer)
    integer, intent(in) :: n, a
    logical :: answer
    integer :: child
    answer = .false.
    child = node(n)%child
    if (node(n)%kind == r_where_stmt) then
      answer = depends_on(child, a)
      child = node(child)%next
    end if
    do while (child > 0 .and. .not. answer)
      select case (node(child)%kind)
      case (r_where_construct_stmt, r_masked_elsewhere_stmt)
        answer = depends_on(behind_name(child), a)
      case (r_where_stmt, r_where_construct)
        answer = is_read_in(child, a)
      case (r_assignment_stmt)
        answer = depends_on(node(node(child)%child)%next, a) .or. has_own_index((node(child)%child))
      end select
      child = node(child)%next
    end do
  end function is_read_in

  ! Each condition and each assignment of where for all indices before the next one. For each index the boxes of two masks are kept,
  ! of the part and of the rest. outer: place of the address of the mask around it for the first index, -1: none
  recursive subroutine write_where_for_all(f, n, outer)
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: n
    integer(int64), intent(in) :: outer
    integer(int64) :: masks, mask, rest, bytes
    integer :: child
    child = node(n)%child
    if (node(n)%kind == r_where_construct) child = behind_name(child)
    bytes = box_bytes(node(child)%rank, .false.)
    call take_for_all(f, 2*bytes, .true., masks)
    rest = outer
    mask = outer
    child = node(n)%child
    if (node(n)%kind == r_where_stmt) then
      call split_for_all(f, child, bytes, outer, masks, rest, mask)
      child = node(child)%next
    end if
    do while (child > 0)
      select case (node(child)%kind)
      case (r_where_construct_stmt, r_masked_elsewhere_stmt)
        call split_for_all(f, (behind_name(child)), bytes, outer, masks, rest, mask)
      case (r_elsewhere_stmt)
        mask = rest
      case (r_end_where_stmt)
      case (r_where_stmt, r_where_construct)
        call write_where_for_all(f, child, mask)
      case default
        if (node(child)%symbol > 0) then
          call call_for_all(f, child, mask, 2*bytes)
        else
          call write_forall_twice(f, (node(child)%child), mask)
        end if
      end select
      child = node(child)%next
    end do
  end subroutine write_where_for_all

  recursive subroutine call_for_all(f, n, masks, step)           ! the procedure for the assignment n. step: from mask to mask
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: n
    integer(int64), intent(in) :: masks, step
    integer(int64) :: mask
    mask = -1
    if (masks >= 0) call reserve_local(8_int64, 8, mask)
    if (masks >= 0) call copy_local(mask, masks, t_u64)
    call open_indices(f, f%levels, .true.)
    call assign_part(n, mask)
    if (masks >= 0) call change_local(mask, t_u64, o_add, step)
    call close_indices(f, f%levels, .true.)
  end subroutine call_for_all

  ! The masks of condition for all indices, from those in rest. outer: what rest was before the first one
  recursive subroutine split_for_all(f, condition, bytes, outer, masks, rest, mask)
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: condition
    integer(int64), intent(in) :: bytes, outer, masks
    integer(int64), intent(inout) :: rest
    integer(int64), intent(out) :: mask
    integer(int64) :: cursor, old, own_mask, own_rest
    call reserve_local(8_int64, 8, cursor)
    call reserve_local(8_int64, 8, old)
    call copy_local(cursor, masks, t_u64)
    if (rest >= 0) call copy_local(old, rest, t_u64)
    call open_indices(f, f%levels, .true.)
    own_rest = -1
    if (rest >= 0) own_rest = old
    call split_mask(condition, own_rest, own_mask)
    call load_local(cursor, t_u64)
    call load_local(own_mask, t_u64)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_copy_memory, t_none)
    call load_local(cursor, t_u64)
    call add_number(o_add, t_u64, bytes)
    call load_local(own_rest, t_u64)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_copy_memory, t_none)
    call change_local(cursor, t_u64, o_add, 2*bytes)
    if (rest >= 0) call change_local(old, t_u64, o_add, 2*bytes)
    call close_indices(f, f%levels, .true.)
    if (rest == outer) then
      call reserve_local(8_int64, 8, rest)
      call copy_local(rest, masks, t_u64)
      call change_local(rest, t_u64, o_add, bytes)
    end if
    mask = masks
  end subroutine split_for_all

  recursive function is_changed_in(mask, first) result(answer)   ! by an assignment of the list
    integer, intent(in) :: mask, first
    logical :: answer
    integer :: n, inner
    answer = .false.
    n = first
    do while (n > 0 .and. .not. answer)
      inner = node(n)%child
      select case (node(n)%kind)
      case (r_assignment_stmt)
        answer = depends_on(mask, inner)
      case (r_forall_stmt, r_forall_construct)
        answer = is_changed_in(mask, (node(inner)%next))
      end select
      n = node(n)%next
    end do
  end function is_changed_in

  recursive subroutine write_for_all(f, n)           ! the statement n once for each index
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: n
    call open_indices(f, f%levels, .true.)
    call write_statement(n)
    call close_indices(f, f%levels, .true.)
  end subroutine write_for_all

  recursive subroutine open_indices(f, levels, has_masks) ! loops over all indices. has_masks: not for the last mask otherwise
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: levels
    logical, intent(in) :: has_masks
    integer(int64) :: rest(20), step(20), cursor
    integer :: k, i, mask
    f%before = prepared_count
    do k = 1, levels                                 ! what is kept for all levels goes on through all loops
      if (f%limits(k) < 0) cycle
      call reserve_local(8_int64, 8, f%limits_cursor(k))
      call copy_local(f%limits_cursor(k), f%limits(k), t_u64)
    end do
    do k = 1, levels
      if (f%masks(k) < 0) cycle
      call reserve_local(8_int64, 8, f%cursor(k))
      call copy_local(f%cursor(k), f%masks(k), t_u64)
    end do
    do k = 1, levels
      cursor = -1
      if (f%limits(k) >= 0) cursor = f%limits_cursor(k)
      call open_header(f%header(k), rest, step, mask, cursor, 0, 0)
      do i = 1, 20
        f%rest(20*(k - 1) + i) = rest(i)
        f%step(20*(k - 1) + i) = step(i)
      end do
      if (mask == 0 .or. k == levels .and. .not. has_masks) cycle
      if (f%masks(k) < 0) then
        call write_condition(mask)
      else
        call change_local(f%cursor(k), t_u64, o_add, 4_int64)
        call load_local(f%cursor(k), t_u64)
        call add_number(o_subtract, t_u64, 4_int64)
        call add_plain(o_load, t_i32)
      end if
      call open_block(o_if)
    end do
  end subroutine open_indices

  recursive subroutine close_indices(f, levels, has_masks)
    type(forall_record), intent(in) :: f
    integer, intent(in) :: levels
    logical, intent(in) :: has_masks
    integer(int64) :: rest(20), step(20)
    integer :: k, i
    do k = levels, 1, -1
      do i = 1, 20
        rest(i) = f%rest(20*(k - 1) + i)
        step(i) = f%step(20*(k - 1) + i)
      end do
      if (mask_of(f%header(k)) > 0 .and. (k < levels .or. has_masks)) call close_block()
      call close_header(f%header(k), rest, step, 0)
    end do
    call forget(f%before)                            ! those of the last round
  end subroutine close_indices

  function mask_of(header) result(mask)              ! 0: none
    integer, intent(in) :: header
    integer :: mask, n
    mask = 0
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind /= r_concurrent_control .and. node(n)%kind > 3000) mask = n
      n = node(n)%next
    end do
  end function mask_of

  function changes_limits(header, first) result(answer)
    integer, intent(in) :: header, first
    logical :: answer
    integer :: n, i
    answer = .false.
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        i = node(node(n)%child)%next
        do while (i > 0)
          if (.not. answer) answer = is_changed_in((node(i)%child), first)
          i = node(i)%next
        end do
      end if
      n = node(n)%next
    end do
  end function changes_limits

  recursive subroutine keep_limits(f)                ! of the last level for all indices around it
    type(forall_record), intent(inout) :: f
    integer(int64) :: memory, cursor, value(3)
    integer :: header, n, k, controls
    header = f%header(f%levels)
    controls = 0
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) controls = controls + 1
      n = node(n)%next
    end do
    f%levels = f%levels - 1
    call take_for_all(f, 24_int64*controls, .true., memory)
    call reserve_local(8_int64, 8, cursor)
    call copy_local(cursor, memory, t_u64)
    call open_indices(f, f%levels, .true.)
    n = node(header)%child
    do while (n > 0)
      if (node(n)%kind == r_concurrent_control) then
        call write_limits(n, value(1), value(2), value(3))
        do k = 1, 3
          call load_local(cursor, t_u64)
          call load_local(value(k), t_i64)
          call add_plain(o_store, t_i64)
          call change_local(cursor, t_u64, o_add, 8_int64)
        end do
      end if
      n = node(n)%next
    end do
    call close_indices(f, f%levels, .true.)
    f%levels = f%levels + 1
    f%limits(f%levels) = memory
  end subroutine keep_limits

  recursive subroutine keep_masks(f, masks)          ! those of the last level for all indices, in their order
    type(forall_record), intent(inout) :: f
    integer(int64), intent(out) :: masks             ! place of the address
    integer(int64) :: cursor
    call take_for_all(f, 4_int64, .false., masks)
    call reserve_local(8_int64, 8, cursor)
    call copy_local(cursor, masks, t_u64)
    call open_indices(f, f%levels, .false.)
    call load_local(cursor, t_u64)
    call write_condition(mask_of(f%header(f%levels)))
    call add_plain(o_store, t_i32)
    call change_local(cursor, t_u64, o_add, 4_int64)
    call close_indices(f, f%levels, .false.)
  end subroutine keep_masks

  recursive subroutine take_for_all(f, bytes, has_masks, memory) ! memory of this size for each index
    type(forall_record), intent(inout) :: f
    integer(int64), intent(in) :: bytes
    logical, intent(in) :: has_masks
    integer(int64), intent(out) :: memory            ! place of the address
    integer(int64) :: count
    call reserve_local(8_int64, 8, count)
    call set_local(count, t_i64, 0_int64)
    call open_indices(f, f%levels, has_masks)
    call change_local(count, t_i64, o_add, bytes)
    call close_indices(f, f%levels, has_masks)
    call open_address(memory)
    call load_local(count, t_i64)
    call take()
    call add_plain(o_store, t_u64)
  end subroutine take_for_all

  recursive function depends_on(n, a) result(answer)             ! n can contain the variable of a, also by another name
    integer, intent(in) :: n, a
    logical :: answer
    integer :: base
    logical :: has_other_names
    base = a
    has_other_names = .false.
    do while (node(base)%kind /= e_name .and. node(base)%child > 0)
      if (node(base)%kind == e_member .and. node(base)%symbol > 0) then
        if (symbol(node(base)%symbol)%is_pointer) has_other_names = .true.
      end if
      base = node(base)%child
    end do
    if (symbol(node(base)%symbol)%is_pointer .or. symbol(node(base)%symbol)%is_target) has_other_names = .true.
    answer = reads(n, (node(base)%symbol), has_other_names)
  end function depends_on

  function has_own_index(a) result(answer)           ! a(a(i))
    integer, intent(in) :: a
    logical :: answer
    integer :: part, child
    answer = .false.
    part = a
    do while (node(part)%kind /= e_name .and. node(part)%child > 0)
      child = node(node(part)%child)%next
      do while (child > 0)
        if (depends_on(child, a)) answer = .true.
        child = node(child)%next
      end do
      part = node(part)%child
    end do
  end function has_own_index

  recursive function reads(n, s, has_other_names) result(answer)
    integer, intent(in) :: n, s
    logical, intent(in) :: has_other_names
    logical :: answer
    integer :: child
    answer = .false.
    if (node(n)%kind == e_call) answer = is_far_known(s)         ! the function can use it itself
    if ((node(n)%kind == e_name .or. node(n)%kind == e_member) .and. node(n)%symbol > 0) then
      if (node(n)%symbol == s) answer = .true.
      if (symbol(s)%is_shared .and. symbol(node(n)%symbol)%is_shared) answer = .true.
      if (symbol(s)%address > 0 .or. symbol(node(n)%symbol)%address > 0) answer = .true.
      if (entry_results > 0 .and. .not. answer) answer = is_result_of_entry(s) .and. is_result_of_entry((node(n)%symbol))
      if (has_other_names .and. (symbol(node(n)%symbol)%is_pointer .or. symbol(node(n)%symbol)%is_target)) answer = .true.
    end if
    if (node(n)%kind == e_name) return
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      answer = reads(child, s, has_other_names)
      child = node(child)%next
    end do
  end function reads

  function is_far_known(s) result(answer)          ! other procedures can know the variable: of a module, a common block or the host
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%argument == 0
  end function is_far_known

  ! First all values, then all assignments. A value stands in memory itself, an array as its box and a text as address and length
  ! masks_of_where: place of the address of the mask for the first index, with place for two behind each other. -1: none
  recursive subroutine write_forall_twice(f, a, masks_of_where)
    type(forall_record), intent(inout) :: f
    integer, intent(in) :: a
    integer(int64), intent(in) :: masks_of_where
    integer(int64) :: mask
    integer(int64) :: memory, cursor, bytes, box
    integer(int64) :: homes, home_cursor, home, home_bytes
    integer :: home_form, b, before, round, form, levels, name, kept_type, index, vectors, i
    integer(int64) :: vector_place(15)
    logical :: keeps_home, is_moved
    keeps_home = has_own_index(a)
    vectors = 0
    home_form = p_address
    home_bytes = 8
    if (node(a)%rank > 0) then
      home_form = p_box
      home_bytes = box_bytes(node(a)%rank, .true.)
    else if (types(node(a)%type)%base == b_character) then
      home_form = p_text
      home_bytes = 16
    end if
    if (keeps_home .and. node(a)%rank > 0 .and. has_vector(a)) then            ! copies of the lists of indices instead
      index = node(node(a)%child)%next
      do while (index > 0)
        if (node(index)%rank > 0) then
          vectors = vectors + 1
          call reserve_local(8_int64, 8, vector_place(vectors))
        end if
        index = node(index)%next
      end do
      home_form = p_vectors
      home_bytes = vectors*box_bytes(1, .true.)
    end if
    call reserve_local(max(home_bytes, 32_int64), 8, home)
    levels = f%levels
    call keep_all_masks(f)
    b = node(a)%next
    form = p_address
    if (node(b)%rank > 0) then
      form = p_box
      bytes = box_bytes(node(b)%rank, .true.)
    else if (types(node(b)%type)%base == b_character) then
      form = p_text
      bytes = 16
    else
      kept_type = node(a)%type
      if (types(node(a)%type)%base < b_character) kept_type = node(b)%type
      bytes = bytes_of(kept_type)
    end if
    call take_for_all(f, bytes, .true., memory)
    if (keeps_home) call take_for_all(f, home_bytes, .true., homes)
    if (keeps_home) call reserve_local(8_int64, 8, home_cursor)
    call reserve_local(8_int64, 8, cursor)
    call reserve_local(max(bytes, 32_int64), 8, box)
    call reserve_local(8_int64, 8, mask)
    before = prepared_count
    do round = 1, 2
      call copy_local(cursor, memory, t_u64)
      if (masks_of_where >= 0) call copy_local(mask, masks_of_where, t_u64)
      if (keeps_home) call copy_local(home_cursor, homes, t_u64)
      call open_indices(f, levels, .true.)
      if (round == 1) then
        if (keeps_home .and. home_form == p_vectors) then
          i = 0
          index = node(node(a)%child)%next
          do while (index > 0)
            if (node(index)%rank > 0) then
              call store_temporary(index, home)
              call load_local(home_cursor, t_u64)
              call add_offset(i*box_bytes(1, .true.))
              call add(o_local, t_none, 0, home)
              call add(o_constant, t_u64, 0, box_bytes(1, .true.))
              call add_plain(o_copy_memory, t_none)
              i = i + 1
            end if
            index = node(index)%next
          end do
        else if (keeps_home) then
          call load_local(home_cursor, t_u64)
          if (home_form == p_address) then
            call write_address(a)
            call add_plain(o_store, t_u64)
          else
            if (home_form == p_text) then
              call store_text(a, home)
              call add(o_local, t_none, 0, home)
            else
              call write_box(a, .false.)
            end if
            call add(o_constant, t_u64, 0, home_bytes)
            call add_plain(o_copy_memory, t_none)
          end if
        end if
        if (form == p_address) then
          call store_value(cursor, kept_type, constant_length(kept_type), b, .true.)
        else
          if (form == p_box) then
            if (masks_of_where >= 0 .and. .not. types(node(b)%type)%is_class .and. .not. has_allocatable(node(b)%type)) &
              needed_mask = mask
            call store_temporary(b, box)
          end if
          if (form == p_text) call store_own_text(b, box)
          call load_local(cursor, t_u64)
          call add(o_local, t_none, 0, box)
          call add(o_constant, t_u64, 0, bytes)
          call add_plain(o_copy_memory, t_none)
        end if
      else
        if (form == p_text) then
          call add(o_local, t_none, 0, box)
          call load_local(cursor, t_u64)
          call add(o_constant, t_u64, 0, bytes)
          call add_plain(o_copy_memory, t_none)
          call set_prepared(b, form, box)
        else
          call set_prepared(b, form, cursor)
        end if
        if (keeps_home) then
          if (home_form == p_vectors) then
            i = 0
            index = node(node(a)%child)%next
            do while (index > 0)
              if (node(index)%rank > 0) then
                i = i + 1
                call add(o_local, t_none, 0, vector_place(i))
                call load_local(home_cursor, t_u64)
                call add_offset((i - 1)*box_bytes(1, .true.))
                call add_plain(o_store, t_u64)
                call set_prepared(index, p_box, vector_place(i))
              end if
              index = node(index)%next
            end do
          else if (home_form == p_box) then
            call set_prepared(a, p_box, home_cursor)
          else
            call add(o_local, t_none, 0, home)
            call load_local(home_cursor, t_u64)
            call add(o_constant, t_u64, 0, home_bytes)
            call add_plain(o_copy_memory, t_none)
            call set_prepared(a, home_form, home)
          end if
        end if
        if (masks_of_where >= 0) then
          call assign_masked(a, b, mask)
        else
          call write_assignment(a, b)
        end if
        call forget(before)
        is_moved = is_temporary(b) .and. (node(b)%rank > 0 .or. node(a)%rank == 0)
        if (has_allocatable(node(b)%type) .and. .not. ends_later(node(b)%type) .and. .not. is_moved) then
          if (form == p_box) call free_array(cursor, node(b)%type)
          if (form == p_address) then
            call request_type(r_free_parts, node(b)%type, name)
            call load_local(cursor, t_u64)
            call add(o_call, t_none, name, 1_int64)
          end if
        end if
      end if
      call change_local(cursor, t_u64, o_add, bytes)
      if (masks_of_where >= 0) call change_local(mask, t_u64, o_add, 2*box_bytes(node(a)%rank, .false.))
      if (keeps_home) call change_local(home_cursor, t_u64, o_add, home_bytes)
      call close_indices(f, levels, .true.)
    end do
  end subroutine write_forall_twice

  ! ------ where. Each part has a mask of its own: what no part before it had, and what its condition selects

  recursive subroutine write_where(n, outer)         ! outer: place of the address of the mask around it, -1: none
    integer, intent(in) :: n
    integer(int64), intent(in) :: outer
    type(statement_record) :: around
    integer(int64) :: mask, rest
    integer :: child
    call open_statement(around)
    mask = outer
    rest = outer
    child = node(n)%child
    if (node(n)%kind == r_where_stmt) then
      call split_mask(child, rest, mask)
      call assign_part(node(child)%next, mask)
      call close_statement(around)
      return
    end if
    do while (child > 0)
      select case (node(child)%kind)
      case (r_where_construct_stmt, r_masked_elsewhere_stmt)
        call split_mask(behind_name(child), rest, mask)
      case (r_elsewhere_stmt)
        mask = rest
      case (r_end_where_stmt)
      case default
        call assign_part(child, mask)
      end select
      child = node(child)%next
    end do
    call close_statement(around)
  end subroutine write_where

  recursive subroutine assign_part(n, mask)
    integer, intent(in) :: n
    integer(int64), intent(in) :: mask
    integer :: a
    if (node(n)%kind == r_where_stmt .or. node(n)%kind == r_where_construct) then
      call write_where(n, mask)
      return
    end if
    a = node(n)%child
    if (node(n)%symbol > 0) then
      if (.not. symbol(interface_or(node(n)%symbol))%is_elemental) &
        call reject(node(n)%token, 'an assignment in where needs an elemental procedure')
      call write_statement_call(n, node(n)%symbol, 0, a, mask)
    else
      call assign_masked(a, node(a)%next, mask)
    end if
  end subroutine assign_part

  recursive subroutine split_mask(condition, rest, mask)         ! gives a new mask, and a new rest without it
    integer, intent(in) :: condition
    integer(int64), intent(inout) :: rest
    integer(int64), intent(out) :: mask
    integer(int64) :: old, address, value
    type(nest_record) :: nest
    integer :: before, rank
    old = rest
    rank = node(condition)%rank
    before = prepared_count
    call prepare(condition)
    call open_extents(condition, rank, nest)
    call open_mask(nest, mask)
    call open_mask(nest, rest)
    call reserve_local(16_int64, 8, value)
    call open_loops(nest)
    call add(o_local, t_none, 0, value)
    call write_condition(condition)
    if (old >= 0) then
      call write_box_element(old, rank)
      call add_plain(o_load, t_i32)
      call add_plain(o_and, t_i32)
    end if
    call add_plain(o_store, t_i32)
    call write_box_element(mask, rank)
    call load_local(value, t_i32)
    call add_plain(o_store, t_i32)
    call open_address(address)
    call write_box_element(rest, rank)
    call add_plain(o_store, t_u64)
    call load_local(address, t_u64)
    call load_local(value, t_i32)
    call add_number(o_xor, t_i32, 1_int64)
    if (old >= 0) then
      call write_box_element(old, rank)
      call add_plain(o_load, t_i32)
      call add_plain(o_and, t_i32)
    end if
    call add_plain(o_store, t_i32)
    call close_nest(nest)
    call forget(before)
  end subroutine split_mask

  subroutine open_mask(nest, place)                  ! a new array of logical values with this shape
    type(nest_record), intent(in) :: nest
    integer(int64), intent(out) :: place
    integer(int64) :: box
    call reserve_local(box_bytes(nest%rank, .false.), 8, box)
    call set_local(box + d_length, t_i64, 4_int64)
    call take_box(box, nest%rank, nest%extent)
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
  end subroutine open_mask

  ! ------ associate, block, select type, select rank

  ! The box of what an associate name stands for. It stays with its target when the pointer gets another one
  subroutine write_kept_box(selector, is_class, changes_pointer)
    integer, intent(in) :: selector
    logical, intent(in) :: is_class, changes_pointer
    integer(int64) :: box, address, bytes
    logical :: is_pointer
    is_pointer = .false.
    if (node(selector)%kind == e_name .or. node(selector)%kind == e_member) then
      if (node(selector)%symbol > 0) is_pointer = symbol(node(selector)%symbol)%is_pointer
    end if
    if (changes_pointer .or. .not. is_pointer .or. node(selector)%rank < 0) then
      call write_own_box(selector, is_class)
      return
    end if
    bytes = box_bytes(node(selector)%rank, is_class .or. types(node(selector)%type)%is_class)
    call open_address(address)
    call write_own_box(selector, is_class)
    call add_plain(o_store, t_u64)
    call reserve_local(box_bytes(node(selector)%rank, .true.), 8, box)
    call add(o_local, t_none, 0, box)
    call load_local(address, t_u64)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_copy_memory, t_none)
    call add(o_local, t_none, 0, box)
  end subroutine write_kept_box

  subroutine name_object(s, selector)                ! an associate name stands for this
    integer, intent(in) :: s, selector
    integer(int64) :: place, box
    object(s)%unit = this_unit
    object(s)%home = h_indirect
    object(s)%selector = selector
    object(s)%is_alias = .true.
    object(s)%length = -1
    object(s)%lower = -1
    object(s)%is_box = node(selector)%rank > 0 .or. types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base == b_any
    call reserve_local(16_int64, 8, object(s)%place)
    if (object(s)%is_box) then
      if (node(selector)%kind == e_parentheses .and. node(selector)%rank > 0) then        ! a copy
        call reserve_local(box_bytes(node(selector)%rank, .true.), 8, box)
        if (types(symbol(s)%type)%is_class) call prepare(node(selector)%child)
        call store_temporary(selector, box)
        if (temporary_is_own) call end_parts_later(selector, box)
        if (types(symbol(s)%type)%is_class) then
          call open_field(box, dimension_place(node(selector)%rank + 1, 0))
          call write_table(node(selector)%child)
          call add_plain(o_store, t_u64)
        end if
        call add(o_local, t_none, 0, object(s)%place)
        call add(o_local, t_none, 0, box)
      else if (is_scattered(selector) .and. .not. types(symbol(s)%type)%is_class) then
        call reserve_local(box_bytes(node(selector)%rank, .true.), 8, box)
        call store_scattered(selector, box)
        call add(o_local, t_none, 0, object(s)%place)
        call add(o_local, t_none, 0, box)
      else
        call add(o_local, t_none, 0, object(s)%place)
        call write_kept_box(selector, types(symbol(s)%type)%is_class, symbol(s)%is_pointer)
      end if
      call add_plain(o_store, t_u64)
      return
    end if
    if (types(symbol(s)%type)%base == b_character) then
      call reserve_local(16_int64, 8, place)
      call store_text(selector, place)
      if (node(selector)%kind == e_parentheses) then ! a copy
        call open_address(box)
        call load_local(place + 8, t_i32)
        call convert(t_i32, t_i64)
        call take()
        call add_plain(o_store, t_u64)
        call load_local(box, t_u64)
        call load_local(place, t_u64)
        call load_local(place + 8, t_i32)
        call convert(t_i32, t_u64)
        call add_plain(o_copy_memory, t_none)
        call copy_local(place, box, t_u64)
      end if
      call copy_local(object(s)%place, place, t_u64)
      object(s)%length = place + 8
    else
      call add(o_local, t_none, 0, object(s)%place)
      call write_reference(selector)
      call add_plain(o_store, t_u64)
    end if
  end subroutine name_object

  subroutine name_remapped(s, selector, first)       ! associate (a(1:n) => b). first: the first pair of bounds
    integer, intent(in) :: s, selector, first
    integer(int64) :: box, stride
    logical :: is_class
    is_class = types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base == b_any
    object(s)%unit = this_unit
    object(s)%home = h_indirect
    object(s)%selector = selector
    object(s)%is_alias = .true.
    object(s)%length = -1
    object(s)%lower = -1
    object(s)%is_box = .true.
    call reserve_local(16_int64, 8, object(s)%place)
    call reserve_local(box_bytes(symbol(s)%rank, is_class), 8, box)
    call add(o_local, t_none, 0, object(s)%place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call remap_pointer(object(s)%place, selector, first, symbol(s)%rank, is_class, stride)
  end subroutine name_remapped

  recursive subroutine write_associate(n)
    integer, intent(in) :: n
    integer :: association, child, selector
    type(statement_record) :: around
    call open_statement(around)
    association = node(node(n)%child)%child
    do while (association > 0)
      if (node(association)%kind == r_association) then
        selector = child_of_kind(association, r_selector)
        if (node(node(association)%child)%next == selector) then
          call name_object(node(association)%symbol, node(selector)%child)
        else
          call name_remapped(node(association)%symbol, node(selector)%child, node(node(association)%child)%next)
        end if
      end if
      association = node(association)%next
    end do
    call open_block(o_block)
    call open_construct(node(n)%child, construct_name(node(n)%child), depth, 0, 0)
    child = node(node(n)%child)%next
    do while (child > 0)
      if (node(child)%kind == r_block) call write_statements(child)
      if (node(child)%next == 0) call write_label(child)
      child = node(child)%next
    end do
    loops = loops - 1
    call close_block()
    call close_statement(around)
  end subroutine write_associate

  recursive subroutine write_block(n)
    integer, intent(in) :: n
    integer :: child
    call open_variables(node(n)%symbol)
    call open_block(o_block)
    call open_construct(node(n)%child, construct_name(node(n)%child), depth, 0, node(n)%symbol)
    child = node(n)%child
    do while (child > 0)
      if (node(child)%kind == r_block .or. node(child)%kind == r_execution_part) call write_statements(child)
      if (node(child)%next == 0) call write_label(child)
      child = node(child)%next
    end do
    loops = loops - 1
    call close_block()
    call free_variables(node(n)%symbol)
  end subroutine write_block

  ! ------ Directives of OpenMP. The threads of a team call the statements of a parallel construct as a procedure. Tasks are done at
  ! once by the thread that finds them, and the only device is this one

  recursive subroutine write_regions()               ! of the procedure that is complete, with those within them
    integer :: i
    i = 1
    do while (i <= regions)
      call write_region(region_node(i), region_name(i), region_outer(i), region_shared(i), i)
      i = i + 1
    end do
  end subroutine write_regions

  recursive subroutine write_region(n, name, outer, shared, number)          ! shared: of do concurrent, 0: a directive
    integer, intent(in) :: n, name, outer, shared, number
    logical :: is_ordered
    is_ordered = keeps_order
    written_part = n
    call open_procedure(name)
    if (shared == 0) call begin_unit((node(n)%symbol))
    if (shared > 0) call begin_unit(symbol(node(node(shared)%child)%symbol)%scope)
    keeps_order = is_ordered
    units = units + 1
    loops = 0
    call open_address(link_place)
    call load_parameter(0_int64)
    call add_plain(o_store, t_u64)
    call set_link(outer)
    call open_kept()
    call open_block(o_block)
    if (shared > 0) then
      call write_shared_rounds(n, shared, outer, region_limits(number), region_amount(number))
    else
      call open_privates(n)
      if (has_both(n)) call call_threads(n_barrier)
      call write_body(n)
      call close_privates(n, -1_int64)
    end if
    call close_block()
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_region

  recursive subroutine write_body(n)
    integer, intent(in) :: n
    integer :: block
    block = child_of_kind(n, r_block)
    if (block > 0) call write_statements(block)
  end subroutine write_body

  recursive subroutine write_directive(n)
    integer, intent(in) :: n
    type(statement_record) :: around
    integer :: c, outer
    if (node(n)%type == d_barrier) call call_threads(n_barrier)
    if (node(n)%type == d_flush) call call_threads(n_keep_order)
    if (node(n)%type == d_error) call write_error_directive(n)
    if (node(n)%type == d_other) then
      c = clause_of(n, k_placement)
      if (c > 0 .and. placements < size(placement)) then
        placements = placements + 1
        placement(placements) = c
      end if
    end if
    if (node(n)%type >= d_barrier) return
    call open_statement(around)
    if (node(n)%type == d_parallel) then
      call write_team(n)
    else
      call open_block(o_block)
      select case (node(n)%type)
      case (d_critical, d_atomic)
        call write_exclusive(n)
      case (d_single, d_workshare)
        call write_single(n)
      case (d_master)
        c = clause_of(n, k_filter)
        call add(o_call, t_i32, n_thread_number, 0_int64)
        if (c > 0) call write_as(node(c)%child, t_i32)
        if (c == 0) call add(o_constant, t_i32, 0, 0_int64)
        call add_plain(o_equal, t_i32)
        call open_block(o_if)
        call write_body(n)
        call close_block()
      case (d_ordered)
        call write_ordered(n)
      case (d_do)
        call write_shared_loop(n)
      case (d_sections)
        call write_sections(n)
      case (d_task, d_target)
        call write_task(n)
      case (d_taskloop)
        call write_task_loop(n)
      case (d_teams)
        call write_teams(n)
      case (d_distribute)
        call write_distribute(n)
      case default
        if (node(n)%type == d_loop) then
          if (is_within(n, d_parallel)) then
            call write_shared_loop(n)
            call close_block()
            call close_statement(around)
            return
          end if
        end if
        if (node(n)%type == d_loop) then
          if (is_within(n, d_teams)) then
            call write_first_team(n)
            call close_block()
            call close_statement(around)
            return
          end if
        end if
        call open_privates(n)
        if (node(n)%type == d_scope) then
          if (has_both(n)) call call_threads(n_barrier)
        end if
        outer = simd_directive
        if (node(n)%type == d_simd) simd_directive = n
        call write_body(n)
        simd_directive = outer
        call close_privates(n, -1_int64)
        if (node(n)%type == d_scope) call end_together(n)
      end select
      call close_block()
    end if
    call close_statement(around)
  end subroutine write_directive

  recursive subroutine write_team(n)                 ! parallel
    integer, intent(in) :: n
    integer :: c, name
    integer(int64) :: place
    call write_region_closure(name, place)
    call add_region(n, name)
    c = clause_of(n, k_if)
    if (c > 0) call write_condition(node(c)%child)
    if (c == 0) call add(o_constant, t_i32, 0, 1_int64)
    c = clause_of(n, k_threads)
    if (c > 0) call write_as(node(c)%child, t_i64)
    if (c == 0) call add(o_constant, t_i64, 0, 0_int64)
    call add(o_local, t_none, 0, place)
    call add(o_call, t_none, n_run_team, 3_int64)
  end subroutine write_team

  subroutine add_region(n, name)
    integer, intent(in) :: n, name
    if (regions == region_limit) call reject(node(n)%token, 'too many parallel constructs in one procedure')
    regions = regions + 1
    region_node(regions) = n
    region_name(regions) = name
    region_outer(regions) = this_unit
    region_shared(regions) = 0
  end subroutine add_region

  recursive subroutine write_task(n)                 ! and target
    integer, intent(in) :: n
    integer :: c, item
    integer(int64) :: before
    c = clause_of(n, k_detach)
    if (c > 0) then                                  ! an event that nobody waits for
      item = node(c)%child
      call write_home(node(item)%symbol)
      call add(o_constant, t_i64, 0, 1_int64)
      call add_plain(o_store, t_i64)
    end if
    call open_privates(n)
    call write_allocators(n, .true.)
    call begin_task(n, before)
    call write_body(n)
    call load_local(before, t_i64)
    call add(o_call, t_none, n_leave_task, 1_int64)
    call write_allocators(n, .false.)
    call close_privates(n, -1_int64)
  end subroutine write_task

  !> The variables of uses_allocators get their allocators in front of the construct and lose them behind it
  recursive subroutine write_allocators(n, is_start)
    integer, intent(in) :: n
    logical, intent(in) :: is_start
    integer :: c, space, traits, p, own
    integer(int64) :: box, count, handle
    c = node(n)%child
    do while (c > 0)
      space = 0
      if (node(c)%kind == r_directive_clause .and. node(c)%type == k_allocators) space = node(c)%child
      do while (space > 0)
        traits = node(space)%next
        own = 0
        p = node(n)%child
        do while (p > 0)
          if (node(p)%kind == r_directive_private) then
            if (node(node(p)%child)%symbol == node(node(traits)%next)%symbol) own = node(p)%symbol
          end if
          p = node(p)%next
        end do
        if (own > 0) then
          call open_address(handle)
          call write_home(own)
          call add_plain(o_store, t_u64)
        end if
        if (own > 0 .and. is_start) then
          call open_address(box)
          call add(o_constant, t_u64, 0, 0_int64)
          call add_plain(o_store, t_u64)
          call open_address(count)
          call add(o_constant, t_i64, 0, 0_int64)
          call add_plain(o_store, t_i64)
          if (node(traits)%kind /= e_empty) then
            call set_box_and_count(traits, box, count)
          end if
          call load_local(handle, t_u64)
          call load_local(box, t_u64)
          call load_local(count, t_i64)
          if (node(space)%kind /= e_empty) call write_as(space, t_i64)
          if (node(space)%kind == e_empty) call add(o_constant, t_i64, 0, 0_int64)
          call add(o_call, t_i64, n_construct_allocator, 3_int64)
          call add_plain(o_store, t_i64)
        else if (own > 0) then
          call load_local(handle, t_u64)
          call add_plain(o_load, t_i64)
          call add(o_call, t_none, n_end_allocator, 1_int64)
        end if
        space = node(node(traits)%next)%next
      end do
      c = node(c)%next
    end do
  end subroutine write_allocators

  recursive subroutine set_box_and_count(e, address, count)      ! of the array e: the address of its elements and their number
    integer, intent(in) :: e
    integer(int64), intent(in) :: address, count
    integer(int64) :: box
    call open_address(box)
    call write_box(e, .false.)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, count)
    call write_box_count(box, 1)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, address)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine set_box_and_count

  subroutine begin_task(n, before)
    integer, intent(in) :: n
    integer(int64), intent(out) :: before
    integer :: c
    call open_address(before)
    c = clause_of(n, k_limit)
    if (c > 0) call write_as(node(c)%child, t_i64)
    if (c == 0) call add(o_constant, t_i64, 0, 0_int64)
    if (node(n)%type == d_target) call add(o_constant, t_i32, 0, 1_int64)
    if (node(n)%type /= d_target) call add(o_constant, t_i32, 0, 0_int64)
    c = clause_of(n, k_final)
    if (c > 0) call write_condition(node(c)%child)
    if (c == 0) call add(o_constant, t_i32, 0, 0_int64)
    call add(o_call, t_i64, n_enter_task, 3_int64)
    call add_plain(o_store, t_i64)
  end subroutine begin_task

  ! taskloop: one task, or as many as grainsize or num_tasks say. Each has variables and first values of its own
  recursive subroutine write_task_loop(n)
    integer, intent(in) :: n
    integer :: chain(10), links, loop, c, i
    type(loop_nest) :: nest
    integer(int64) :: task, count, before, way
    c = clause_of(n, k_tasks)
    if (c == 0) c = clause_of(n, k_grain)
    loop = 0
    if (c > 0) call find_loop(n, chain, links, loop)
    if (loop == 0) then
      call write_task(n)
      return
    end if
    call reserve_local(8_int64, 8, task)
    call set_local(task, t_i64, 0_int64)
    call open_address(count)
    call write_as(node(c)%child, t_i64)
    call add_plain(o_store, t_i64)
    call open_block(o_loop)
    call open_privates(n)
    do i = 1, links
      call open_privates_of_part(chain(i))
    end do
    call begin_shares(n, loop, nest)
    call find_linear_steps(n, nest)
    call begin_task(n, before)
    call reserve_local(8_int64, 8, nest%share_first)
    call reserve_local(8_int64, 8, nest%share_last)
    call add(o_local, t_none, 0, nest%share_last)
    call add(o_local, t_none, 0, nest%share_first)
    call add(o_constant, t_i32, 0, int(node(c)%rank, int64))
    way = 0
    if (node(c)%type == k_grain) way = 1
    call add(o_constant, t_i32, 0, way)
    call load_local(count, t_i64)
    call load_local(nest%total, t_i64)
    call load_local(task, t_i64)
    call add(o_call, t_none, n_share_task, 7_int64)
    call open_address(nest%at)
    call load_local(nest%share_first, t_i64)
    call add_plain(o_store, t_i64)
    call open_address(nest%is_last)
    call add(o_constant, t_i32, 0, 0_int64)
    call add_plain(o_store, t_i32)
    call open_block(o_block)
    call load_local(nest%at, t_i64)
    call load_local(nest%share_last, t_i64)
    call add_plain(o_greater, t_i64)
    call branch(depth, .true.)
    call open_block(o_loop)
    call set_loop_variables(nest)
    call set_linear_variables(n, nest)
    call write_loop_body(node(nest%loop(nest%count))%child, depth - 1)
    call change_local(nest%at, t_i64, o_add, 1_int64)
    call load_local(nest%at, t_i64)
    call load_local(nest%share_last, t_i64)
    call add_plain(o_less_equal, t_i64)
    call branch(depth, .true.)
    call close_block()
    call load_local(nest%at, t_i64)
    call load_local(nest%total, t_i64)
    call add_plain(o_less, t_i64)
    call branch(depth, .true.)
    call set_local(nest%is_last, t_i32, 1_int64)
    call close_block()
    call load_local(nest%is_last, t_i32)
    call open_block(o_if)
    call set_last_variables(nest)
    call set_linear_variables(n, nest)
    call close_block()
    call load_local(before, t_i64)
    call add(o_call, t_none, n_leave_task, 1_int64)
    call free_linear_arrays(n, nest)
    do i = links, 1, -1
      call close_privates(chain(i), nest%is_last)
    end do
    call close_privates(n, nest%is_last)
    call change_local(task, t_i64, o_add, 1_int64)
    call load_local(nest%share_last, t_i64)
    call add_number(o_add, t_i64, 1_int64)
    call load_local(nest%total, t_i64)
    call add_plain(o_less, t_i64)
    call branch(depth, .true.)
    call close_block()
  end subroutine write_task_loop

  recursive subroutine write_error_directive(n)      ! at (compilation) has said everything
    integer, intent(in) :: n
    integer :: c, fatal, word
    type(statement_record) :: around
    c = clause_of(n, k_at)
    if (c == 0) return
    call enter_text(spelling, 'execution', word)
    if (token(node(c)%rank)%value /= word) return
    fatal = 1
    c = clause_of(n, k_severity)
    if (c > 0) then
      call enter_text(spelling, 'warning', word)
      if (token(node(c)%rank)%value == word) fatal = 0
    end if
    call open_statement(around)
    c = clause_of(n, k_message)
    if (c > 0) then
      call write_text(node(c)%child)
    else
      call add(o_constant, t_i64, 0, 0_int64)        ! an empty text
      call add(o_constant, t_i32, 0, 0_int64)
    end if
    call add(o_constant, t_i32, 0, int(fatal, int64))
    call add(o_call, t_none, n_report_error, 3_int64)
    call close_statement(around)
  end subroutine write_error_directive

  recursive subroutine write_teams(n)                ! one after the other
    integer, intent(in) :: n
    integer(int64) :: count, limit, team, rest
    call begin_teams(n, count, limit)
    call reserve_local(8_int64, 8, team)
    call set_local(team, t_i64, 0_int64)
    call open_address(rest)
    call load_local(count, t_i64)
    call add_plain(o_store, t_i64)
    call open_counted_loop(rest)
    call load_local(limit, t_i64)
    call load_local(count, t_i64)
    call load_local(team, t_i64)
    call add(o_call, t_none, n_set_team, 3_int64)
    call open_block(o_block)
    call open_privates(n)
    call write_body(n)
    call close_privates(n, -1_int64)
    call close_block()
    call change_local(team, t_i64, o_add, 1_int64)
    call close_counted_loop(rest)
    call add(o_constant, t_i64, 0, -1_int64)
    call add(o_constant, t_i64, 0, 1_int64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add(o_call, t_none, n_set_team, 3_int64)
  end subroutine write_teams

  recursive subroutine write_distribute(n)           ! a loop with parallel within it is done by the first team alone
    integer, intent(in) :: n
    integer :: chain(10), links, loop
    if (node(n)%symbol > 0) call find_loop(n, chain, links, loop)
    if (loop == 0) then
      call write_first_team(n)
    else
      call write_shared_loop(n)
    end if
  end subroutine write_distribute

  recursive subroutine write_first_team(n)
    integer, intent(in) :: n
    call write_first_of_all(n_is_first_team)
    call open_block(o_if)
    call open_privates(n)
    call write_body(n)
    call close_privates(n, -1_int64)
    call close_block()
  end subroutine write_first_team

  subroutine end_together(n)                         ! the threads wait for each other
    integer, intent(in) :: n
    if (clause_of(n, k_nowait) == 0) call call_threads(n_barrier)
  end subroutine end_together

  recursive subroutine write_exclusive(n)
    integer, intent(in) :: n
    integer :: name, t
    integer(int64) :: length
    if (node(n)%type == d_atomic) then
      if (can_be_exchanged(atomic_variable(n))) then
        call write_atomic(n, atomic_variable(n))
        return
      end if
      call call_threads(n_begin_exclusive)
      call write_body(n)
      call call_threads(n_end_exclusive)
      return
    end if
    t = node(n)%token + 3                            ! omp critical (name)
    name = 0
    length = 0
    if (is_name_of_critical(n)) call write_spelling(token(t)%value, name, length)
    call call_critical(n_begin_critical, name, length)
    call write_body(n)
    call call_critical(n_end_critical, name, length)
  end subroutine write_exclusive

  ! The statements of atomic work with a copy of the variable x. It becomes the new value if x is still what it was, otherwise they
  ! work once more. All variables of 4 or 8 bytes are changed in this way, others with a lock
  recursive subroutine write_atomic(n, x)
    integer, intent(in) :: n, x
    integer(int64) :: place, old, copy
    integer :: type, name, before
    logical :: changes
    type = t_i32
    if (type_bytes(ir_type(node(x)%type)) == 8) type = t_i64
    changes = clause_of(n, k_read) == 0 .and. clause_of(n, k_write) == 0
    if (clause_of(n, k_word) > 0) call call_threads(n_keep_order)
    call open_address(place)
    call write_address(x)
    call add_plain(o_store, t_u64)
    call reserve_local(8_int64, 8, old)
    call reserve_local(8_int64, 8, copy)
    before = prepared_count
    call use_copy((node(n)%child), x, copy)
    call open_block(o_block)
    call open_block(o_loop)
    call add_plain(o_fence, t_none)
    if (clause_of(n, k_write) == 0) then
      call add(o_local, t_none, 0, old)
      call load_local(place, t_u64)
      call add_plain(o_load, type)
      call add_plain(o_store, type)
      call copy_local(copy, old, type)
    end if
    call write_body(n)
    if (changes) then
      call load_local(copy, type)
      call load_local(old, type)
      call load_local(place, t_i64)
      name = n_exchange_if
      if (type == t_i64) name = n_exchange_long_if
      call add(o_call, type, name, 3_int64)
      call load_local(old, type)
      call add_plain(o_not_equal, type)
      call branch(depth, .true.)
    else if (clause_of(n, k_write) > 0) then
      call load_local(place, t_u64)
      call load_local(copy, type)
      call add_plain(o_store, type)
    end if
    call close_block()
    call close_block()
    call forget(before)
    call add_plain(o_fence, t_none)
    if (clause_of(n, k_word) > 0) call call_threads(n_keep_order)
  end subroutine write_atomic

  recursive subroutine use_copy(first, x, copy)      ! instead of x, in this node and those behind it
    integer, intent(in) :: first, x
    integer(int64), intent(in) :: copy
    integer :: n
    n = first
    do while (n > 0)
      if (is_alike(n, x)) then
        call set_prepared(n, p_value, copy)
      else
        call use_copy((node(n)%child), x, copy)
      end if
      n = node(n)%next
    end do
  end subroutine use_copy

  recursive function is_alike(a, b) result(answer)   ! written in the same way, also with calls
    integer, intent(in) :: a, b
    logical :: answer
    integer :: i, k
    answer = same_values(a, b)
    if (answer .or. node(a)%child == 0) return
    if (node(a)%kind /= node(b)%kind .or. node(a)%symbol /= node(b)%symbol .or. node(a)%type /= node(b)%type) return
    i = node(a)%child
    k = node(b)%child
    do while (i > 0 .and. k > 0)
      if (.not. is_alike(i, k)) return
      i = node(i)%next
      k = node(k)%next
    end do
    answer = i == 0 .and. k == 0
  end function is_alike

  function can_be_exchanged(x) result(answer)
    integer, intent(in) :: x
    logical :: answer
    integer :: base
    answer = .false.
    if (x == 0) return
    base = types(node(x)%type)%base
    if (base /= b_integer .and. base /= b_real .and. base /= b_logical) return
    answer = ir_type(node(x)%type) == t_f32 .or. ir_type(node(x)%type) == t_f64
    if (base /= b_real) answer = type_bytes(ir_type(node(x)%type)) == 4 .or. type_bytes(ir_type(node(x)%type)) == 8
  end function can_be_exchanged

  function atomic_variable(n) result(x)              ! that all threads use
    integer, intent(in) :: n
    integer :: x, s, second
    x = 0
    s = child_of_kind(n, r_block)
    if (s > 0) s = node(s)%child
    if (s == 0) return
    if (node(s)%kind == r_block_construct) then
      s = child_of_kind(s, r_block)
      if (s > 0) s = node(s)%child
      if (s == 0) return
    end if
    second = node(s)%next
    if (second > 0) then
      if (node(second)%kind /= r_assignment_stmt) s = second           ! v = x; if (x == e) x = d
    end if
    if (node(s)%kind == r_if_stmt) then
      s = node(node(s)%child)%next
    else if (node(s)%kind == r_if_construct) then
      s = child_of_kind(s, r_block)
      if (s > 0) s = node(s)%child
      if (s == 0) return
    else if (second > 0) then
      if (is_alike(node(node(s)%child)%next, node(second)%child)) s = second           ! v = x; x = x + e
    end if
    if (node(s)%kind /= r_assignment_stmt) return
    x = node(s)%child
    if (clause_of(n, k_read) > 0) x = node(x)%next
  end function atomic_variable

  function is_name_of_critical(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = is_symbol(node(n)%token + 2, '(', ' ')
  end function is_name_of_critical

  subroutine call_critical(procedure_name, name, length)
    integer, intent(in) :: procedure_name, name
    integer(int64), intent(in) :: length
    if (name > 0) call add(o_address, t_none, name, 0_int64)
    if (name == 0) call add(o_constant, t_u64, 0, 0_int64)
    call add(o_constant, t_i32, 0, length)
    call add(o_call, t_none, procedure_name, 2_int64)
  end subroutine call_critical

  recursive subroutine write_single(n)
    integer, intent(in) :: n
    integer(int64) :: is_first
    integer :: p, count
    call open_privates(n)
    call open_address(is_first)
    call write_first_of_all(n_begin_single)
    call add_plain(o_store, t_i32)
    call load_local(is_first, t_i32)
    call open_block(o_if)
    call write_body(n)
    count = 0
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type == f_copyprivate) then
        count = count + 1
        call write_home(node(node(p)%child)%symbol)
        call add(o_constant, t_i64, 0, int(count, int64))
        call add(o_call, t_none, n_offer, 2_int64)
      end if
      p = node(p)%next
    end do
    call close_block()
    if (count > 0) then
      call call_threads(n_barrier)
      call load_local(is_first, t_i32)
      call add_number(o_equal, t_i32, 0_int64)
      call open_block(o_if)
      call take_offers(n)
      call close_block()
      call call_threads(n_barrier)
    else
      call end_together(n)
    end if
    call close_privates(n, -1_int64)
  end subroutine write_single

  recursive subroutine take_offers(n)                ! copyprivate
    integer, intent(in) :: n
    integer :: p, count, s
    integer(int64) :: place, old
    count = 0
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type == f_copyprivate) then
        count = count + 1
        call open_address(place)
        call add(o_constant, t_i64, 0, int(count, int64))
        call add(o_call, t_i64, n_offered, 1_int64)
        call add_plain(o_store, t_i64)
        call open_alias(p, place)
        s = node(node(p)%child)%symbol
        if (types(symbol(s)%type)%is_class .and. symbol(s)%is_allocatable) then      ! allocated again with the value
          call open_address(old)
          call write_home(s)
          call add_plain(o_store, t_u64)
          call free_box(old, symbol(s)%type, symbol(s)%rank)
        end if
        call write_first_values(p)
      end if
      p = node(p)%next
    end do
  end subroutine take_offers

  recursive subroutine write_first_values(p)
    integer, intent(in) :: p
    integer :: part, s
    logical :: can_miss
    s = node(node(p)%child)%symbol
    can_miss = .false.
    if (node(node(p)%child)%kind == e_name) can_miss = symbol(s)%is_optional
    if (can_miss) call write_presence(s)
    if (can_miss) call open_block(o_if)
    part = node(node(p)%child)%next
    without_final = node(p)%type /= f_copyin         ! a new variable has no old value
    do while (node(part)%next > 0)
      call write_value_part(part)
      part = node(part)%next
    end do
    without_final = .false.
    if (can_miss) call close_block()
  end subroutine write_first_values

  recursive subroutine write_value_part(n)           ! the statement for a first or last value
    integer, intent(in) :: n
    if (node(n)%kind /= e_empty) call write_statement(n)
  end subroutine write_value_part

  recursive subroutine write_ordered(n)
    integer, intent(in) :: n
    integer :: c
    c = clause_of(n, k_depend)
    if (c == 0) then
      call call_threads(n_begin_ordered)
      call write_body(n)
      call call_threads(n_end_ordered)
      return
    end if
    c = node(n)%child
    do while (c > 0)
      if (node(c)%type == k_depend .and. node(c)%rank > 0) then
        if (node(c)%rank == 1) then
          if (ordered_nest%rest == ordered_nest%count) call call_threads(n_post)
        else if (ordered_nest%count > 0) then
          call write_iteration_of(c, ordered_nest)
          call add(o_call, t_none, n_wait_for, 1_int64)
        end if
      end if
      c = node(c)%next
    end do
  end subroutine write_ordered

  ! Memory and first values of the variables that the construct has for itself
  recursive subroutine open_privates(n)
    integer, intent(in) :: n
    integer :: p
    integer(int64) :: place
    logical :: is_copied
    is_copied = .false.
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private) then
        if (node(p)%type == f_copyin) then
          call open_address(place)
          call write_first_copy(node(node(p)%child)%symbol)
          call add_plain(o_store, t_i64)
          call open_alias(p, place)
          if (symbol(node(p)%symbol)%is_allocatable) call free_other_copy(p, place)
          is_copied = .true.
        else if (node(p)%type /= f_copyprivate) then
          call open_own(p)
        end if
      end if
      p = node(p)%next
    end do
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type /= f_copyprivate) call write_first_values(p)
      p = node(p)%next
    end do
    if (is_copied) call call_threads(n_barrier)
  end subroutine open_privates

  subroutine free_other_copy(p, place)               ! the allocatable variable of this thread, unless it is the one that is copied
    integer, intent(in) :: p
    integer(int64), intent(in) :: place
    integer :: s
    integer(int64) :: address
    s = node(node(p)%child)%symbol
    call open_address(address)
    call write_home(s)
    call add_plain(o_store, t_u64)
    call load_local(address, t_u64)
    call load_local(place, t_u64)
    call add_plain(o_not_equal, t_u64)
    call open_block(o_if)
    call free_box(address, symbol(s)%type, symbol(s)%rank)
    call close_block()
  end subroutine free_other_copy

  ! Last values and the end of the memory. is_last: place of the answer whether this thread had the last iteration, -1: it had
  recursive subroutine close_privates(n, is_last)
    integer, intent(in) :: n
    integer(int64), intent(in) :: is_last
    logical :: has_reduction, has_last, is_together
    call find_last_values(n, has_last, has_reduction)
    if (has_last) then
      if (is_last >= 0) call load_local(is_last, t_i32)
      if (is_last < 0) call add(o_constant, t_i32, 0, 1_int64)
      call open_block(o_if)
      call write_last_values(n, .false.)
      call close_block()
    end if
    if (has_reduction) then
      is_together = node(n)%kind == r_directive_construct .and. node(n)%type /= d_simd
      if (is_together) call call_threads(n_begin_exclusive)
      call write_last_values(n, .true.)
      if (is_together) call call_threads(n_end_exclusive)
    end if
    call free_privates(n)
  end subroutine close_privates

  subroutine find_last_values(n, has_last, has_reduction)
    integer, intent(in) :: n
    logical, intent(out) :: has_last, has_reduction
    integer :: p
    has_last = .false.
    has_reduction = .false.
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private) then
        if (node(last_part(p))%kind /= e_empty) then
          if (node(p)%type == f_reduction) has_reduction = .true.
          if (node(p)%type /= f_reduction) has_last = .true.
        end if
      end if
      p = node(p)%next
    end do
  end subroutine find_last_values

  function is_simd_sum(s) result(answer)             ! in a reduction of the simd around the statement
    integer, intent(in) :: s
    logical :: answer
    integer :: p
    answer = .false.
    if (simd_directive == 0) return
    p = node(simd_directive)%child
    do while (p > 0 .and. .not. answer)
      if (node(p)%kind == r_directive_private) answer = node(p)%type == f_reduction .and. node(p)%symbol == s
      p = node(p)%next
    end do
  end function is_simd_sum

  recursive subroutine write_last_values(n, is_reduction)
    integer, intent(in) :: n
    logical, intent(in) :: is_reduction
    integer :: p
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private) then
        if ((node(p)%type == f_reduction) .eqv. is_reduction) call write_value_part(last_part(p))
      end if
      p = node(p)%next
    end do
  end subroutine write_last_values

  recursive subroutine write_shared_loop(n)
    integer, intent(in) :: n
    integer :: chain(10), links, loop, i, c, kind
    type(loop_nest) :: nest, outside
    integer(int64) :: is_first
    logical :: is_together
    call open_privates(n)
    is_together = has_both(n)
    if (node(n)%type == d_distribute) is_together = .false.        ! one thread for all teams
    call find_loop(n, chain, links, loop)
    if (loop == 0) then                              ! do while, do concurrent: one thread
      if (is_together) call call_threads(n_barrier)
      call open_address(is_first)
      call write_first_of_all(n_begin_single)
      call add_plain(o_store, t_i32)
      call load_local(is_first, t_i32)
      call open_block(o_if)
      call write_body(n)
      call close_block()
      call close_privates(n, is_first)
      call end_together(n)
      return
    end if
    do i = 1, links
      call open_privates_of_part(chain(i))
    end do
    call begin_shares(n, loop, nest)
    call find_linear_steps(n, nest)
    if (is_together) call call_threads(n_barrier)
    c = clause_of(n, k_ordered)
    nest%rest = nest%count
    if (c > 0) then
      if (node(c)%rank > 0) nest%rest = node(c)%rank
    end if
    kind = 0
    if (node(n)%type /= d_distribute) kind = schedule_kind(n)
    call open_shares(n, nest, kind)
    if (c > 0) then
      call load_local(nest%at, t_i64)
      call add(o_call, t_none, n_begin_iteration, 1_int64)
    end if
    call set_loop_variables(nest)
    call set_linear_variables(n, nest)
    outside = ordered_nest
    ordered_nest = nest
    call write_loop_body(node(nest%loop(nest%count))%child, depth - 3)
    ordered_nest = outside
    if (c > 0) call call_threads(n_end_iteration)
    call close_shares(nest)
    call load_local(nest%is_last, t_i32)
    call open_block(o_if)
    call set_last_variables(nest)
    call add(o_local, t_none, 0, nest%at)
    call load_local(nest%total, t_i64)
    call add_plain(o_store, t_i64)
    call set_linear_variables(n, nest)
    call close_block()
    call free_linear_arrays(n, nest)
    do i = links, 1, -1
      call close_privates(chain(i), nest%is_last)
    end do
    call close_privates(n, nest%is_last)
    if (kind == 0) return
    call call_threads(n_end_loop)
    call end_together(n)
  end subroutine write_shared_loop

  recursive subroutine open_privates_of_part(n)
    integer, intent(in) :: n
    call open_privates(n)
  end subroutine open_privates_of_part

  recursive subroutine set_linear_variables(n, nest) ! the first value and the steps so far
    integer, intent(in) :: n
    type(loop_nest), intent(in) :: nest
    integer :: p, own, type, count
    integer(int64) :: offset
    count = 0
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type == f_linear) then
        count = count + 1
        own = node(p)%symbol
        type = ir_type(symbol(own)%type)
        if (symbol(own)%rank > 0) then
          call reserve_local(8_int64, 8, offset)
          call set_local(offset, t_i64, 0_int64)
          call open_block(o_block)
          call open_block(o_loop)
          call load_local(offset, t_i64)
          call load_local(nest%linear_bytes(count), t_i64)
          call add_plain(o_greater_equal, t_i64)
          call branch(depth - 1, .true.)
          call load_local(nest%linear_place(count), t_u64)
          call load_local(offset, t_u64)
          call add_plain(o_add, t_u64)
          call load_local(nest%linear_first(count), t_u64)
          call load_local(offset, t_u64)
          call add_plain(o_add, t_u64)
          call add_plain(o_load, type)
          call convert(type, t_i64)
          call write_linear_value(nest, count, type)
          call change_local(offset, t_i64, o_add, bytes_of(symbol(own)%type))
          call branch(depth, .false.)
          call close_block()
          call close_block()
        else if (.not. is_loop_variable(nest, own)) then
          call write_address(own_name(p))
          call load_local(nest%linear_first(count), t_i64)
          call write_linear_value(nest, count, type)
        end if
      end if
      p = node(p)%next
    end do
  end subroutine set_linear_variables

  subroutine write_linear_value(nest, count, type)   ! the address and the first value stand on the stack
    type(loop_nest), intent(in) :: nest
    integer, intent(in) :: count, type
    call load_local(nest%at, t_i64)
    call load_local(nest%linear_step(count), t_i64)
    call add_plain(o_multiply, t_i64)
    call add_plain(o_add, t_i64)
    call convert(t_i64, type)
    call add_plain(o_store, type)
  end subroutine write_linear_value

  function own_name(p) result(name)                  ! node of the private variable in the statement for the last value
    integer, intent(in) :: p
    integer :: name
    name = node(node(last_part(p))%child)%next
  end function own_name

  recursive subroutine find_linear_steps(n, nest)
    integer, intent(in) :: n
    type(loop_nest), intent(inout) :: nest
    integer :: p, c, own, count, type
    count = 0
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type == f_linear) then
        c = linear_clause(n, token(node(p)%token)%value)
        own = node(p)%symbol
        type = ir_type(symbol(own)%type)
        if (types(symbol(own)%type)%base /= b_integer) call reject(node(p)%token, 'linear needs an integer')
        if (count == linear_limit) call reject(node(p)%token, 'too many variables')
        count = count + 1
        call open_address(nest%linear_step(count))
        if (c > 0) call write_as(c, t_i64)
        if (c == 0) call add(o_constant, t_i64, 0, 1_int64)
        call add_plain(o_store, t_i64)
        if (symbol(own)%rank > 0) then
          call save_linear_array(own_name(p), nest, count)
        else
          call open_address(nest%linear_first(count))
          call write_address(own_name(p))
          call add_plain(o_load, type)
          call convert(type, t_i64)
          call add_plain(o_store, t_i64)
        end if
      end if
      p = node(p)%next
    end do
  end subroutine find_linear_steps

  recursive subroutine save_linear_array(own, nest, count)       ! own: node with the name. It has no gaps
    integer, intent(in) :: own, count
    type(loop_nest), intent(inout) :: nest
    integer(int64) :: box
    call reserve_local(8_int64, 8, nest%linear_bytes(count))
    call reserve_local(8_int64, 8, nest%linear_first(count))
    call set_local(nest%linear_bytes(count), t_i64, 0_int64)
    call open_address(nest%linear_place(count))
    call open_array(own, box)
    call write_array_start(own, box)
    call add_plain(o_store, t_u64)
    call load_local(nest%linear_place(count), t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call add(o_local, t_none, 0, nest%linear_bytes(count))
    call write_size(own, 0)
    call add_number(o_multiply, t_i64, bytes_of(node(own)%type))
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, nest%linear_first(count))
    call load_local(nest%linear_bytes(count), t_i64)
    call add(o_call, t_i64, n_allocate, 1_int64)
    call add_plain(o_store, t_i64)
    call load_local(nest%linear_first(count), t_u64)
    call load_local(nest%linear_place(count), t_u64)
    call load_local(nest%linear_bytes(count), t_u64)
    call add_plain(o_copy_memory, t_none)
    call close_block()
  end subroutine save_linear_array

  subroutine free_linear_arrays(n, nest)
    integer, intent(in) :: n
    type(loop_nest), intent(in) :: nest
    integer :: p, count
    count = 0
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type == f_linear) then
        count = count + 1
        if (symbol(node(p)%symbol)%rank > 0) then
          call load_local(nest%linear_bytes(count), t_i64)
          call add_number(o_greater, t_i64, 0_int64)
          call open_block(o_if)
          call load_local(nest%linear_bytes(count), t_i64)
          call load_local(nest%linear_first(count), t_u64)
          call add(o_call, t_none, n_free, 2_int64)
          call close_block()
        end if
      end if
      p = node(p)%next
    end do
  end subroutine free_linear_arrays

  function linear_clause(n, name) result(step)       ! node, 0: the step is 1
    integer, intent(in) :: n, name
    integer :: step, c, item
    step = 0
    c = node(n)%child
    do while (c > 0)
      if (node(c)%type == k_linear .and. node(c)%kind /= r_directive_private) then
        item = node(c)%child
        do while (item > 0)
          if (token(node(item)%token)%value == name) step = node(c)%rank
          item = node(item)%next
        end do
      end if
      c = node(c)%next
    end do
  end function linear_clause

  recursive subroutine write_sections(n)
    integer, intent(in) :: n
    type(loop_nest) :: nest
    integer :: section, k, number
    call open_privates(n)
    if (has_both(n)) call call_threads(n_barrier)
    nest%count = 0
    section = 0
    k = child_of_kind(n, r_block)
    if (k > 0) section = node(k)%child
    k = section
    number = 0
    do while (k > 0)
      number = number + 1
      if (has_statements(k)) nest%count = number     ! an empty one at the end is none, as with gfortran
      k = node(k)%next
    end do
    call reserve_local(8_int64, 8, nest%total)
    call set_local(nest%total, t_i64, int(nest%count, int64))
    call open_shares(n, nest, 2)
    k = 0
    do while (section > 0)
      call load_local(nest%at, t_i64)
      call add_number(o_equal, t_i64, int(k, int64))
      call open_block(o_if)
      call write_body(section)
      call close_block()
      k = k + 1
      section = node(section)%next
    end do
    call close_shares(nest)
    call close_privates(n, nest%is_last)
    call call_threads(n_end_loop)
    call end_together(n)
  end subroutine write_sections

  function has_statements(section) result(answer)
    integer, intent(in) :: section
    logical :: answer
    integer :: block
    block = child_of_kind(section, r_block)
    answer = .false.
    if (block > 0) answer = node(block)%child > 0
  end function has_statements

  ! ------ Images: there is one, so no statement waits

  recursive subroutine write_critical(n)             ! critical or change team, whose coarrays have other names
    integer, intent(in) :: n
    integer :: child
    type(statement_record) :: around
    call open_statement(around)
    call clear_status(node(n)%child)
    child = node(node(n)%child)%child
    do while (child > 0)
      if (node(child)%kind == r_coarray_association) then
        call name_object(node(child)%symbol, node(node(node(child)%child)%next)%child)
      end if
      child = node(child)%next
    end do
    if (node(n)%kind == r_change_team_construct) then
      call write_derived(node(child_of_kind(node(n)%child, r_team_value))%child)
      call add_plain(o_load, t_i64)
      call add(o_call, t_none, n_change_team, 1_int64)
    end if
    call open_block(o_block)
    call open_construct(node(n)%child, construct_name(node(n)%child), depth, 0, 0)
    child = node(node(n)%child)%next
    do while (child > 0)
      if (node(child)%kind == r_block) call write_statements(child)
      if (node(child)%next == 0) then
        call write_label(child)
        call clear_status(child)
      end if
      child = node(child)%next
    end do
    loops = loops - 1
    call close_block()
    if (node(n)%kind == r_change_team_construct) then
      call free_coarrays(node(n)%child)
      call add(o_call, t_none, n_end_team, 0_int64)
    end if
    call close_statement(around)
  end subroutine write_critical

  recursive subroutine free_coarrays(first)          ! those that statements in the construct allocated, as end team does
    integer, intent(in) :: first
    integer :: n, a
    integer(int64) :: place
    n = first
    do while (n > 0)
      if (node(n)%kind == r_allocation) then
        a = node(n)%child
        if (node(a)%kind == e_images) then
          a = node(a)%child
          if (node(a)%kind /= e_name .and. node(a)%kind /= e_member) a = node(a)%child
          call open_address(place)
          call write_box_address(a)
          call add_plain(o_store, t_u64)
          call free_box(place, node(a)%type, node(a)%rank)
        end if
      else if (node(n)%child > 0) then
        call free_coarrays(node(n)%child)
      end if
      n = node(n)%next
    end do
  end subroutine free_coarrays

  subroutine clear_status(n)                         ! stat = 0, if it is asked for. It can stand in the parts of parts
    integer, intent(in) :: n
    integer :: status
    status = status_of(n)
    if (status > 0) call set_status(status)
  end subroutine clear_status

  recursive function status_of(n) result(status)
    integer, intent(in) :: n
    integer :: status, child
    status = 0
    child = node(n)%child
    do while (child > 0 .and. status == 0)
      if (node(child)%kind == r_sync_stat .or. node(child)%kind == r_lock_stat) then
        if (token(node(child)%token)%value == w_stat .and. node(child)%child > 0) then
          status = node(child)%child
          if (node(status)%kind == r_sync_stat) status = node(status)%child
        end if
      else if (node(child)%kind == r_event_wait_spec .or. node(child)%kind == r_form_team_spec) then
        status = status_of(child)
      end if
      child = node(child)%next
    end do
  end function status_of

  subroutine write_event(n, event)                   ! its first component counts the posts
    integer, intent(in) :: n, event
    integer(int64) :: place
    integer :: child, limit
    limit = 0
    child = node(event)%next
    do while (child > 0)
      if (node(child)%kind == r_until_spec) limit = node(child)%child
      child = node(child)%next
    end do
    call open_address(place)
    call write_address(event)
    call add_plain(o_store, t_u64)
    call load_local(place, t_u64)
    call load_local(place, t_u64)
    call add_plain(o_load, t_i64)
    if (node(n)%kind == r_event_post_stmt) then
      call add_number(o_add, t_i64, 1_int64)
    else if (limit > 0) then
      call write_as(limit, t_i64)
      call add_plain(o_subtract, t_i64)
    else
      call add_number(o_subtract, t_i64, 1_int64)
    end if
    call add_plain(o_store, t_i64)
    call clear_status(n)
  end subroutine write_event

  subroutine write_lock(n, lock)                     ! its first component is 1 if it is locked
    integer, intent(in) :: n, lock
    integer :: child, got
    child = node(lock)%next
    got = 0
    do while (child > 0)
      if (node(child)%kind == r_lock_stat .and. node(child)%child > 0 .and. token(node(child)%token)%value /= w_stat .and. &
          token(node(child)%token)%value /= w_errmsg) got = node(child)%child
      child = node(child)%next
    end do
    if (got > 0) then                                ! acquired_lock =
      call write_address(got)
      call write_address(lock)
      call add_plain(o_load, t_i64)
      call add_number(o_equal, t_i64, 0_int64)
      call convert(t_i32, ir_type(node(got)%type))
      call add_plain(o_store, ir_type(node(got)%type))
    end if
    call write_address(lock)
    if (node(n)%kind == r_lock_stmt) call add(o_constant, t_i64, 0, 1_int64)
    if (node(n)%kind /= r_lock_stmt) call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_store, t_i64)
    call clear_status(n)
  end subroutine write_lock

  ! Guards in the order of their choice: type is, then class is with the type that extends most others, then default
  recursive subroutine write_type_selection(n)
    integer, intent(in) :: n
    integer :: stmt, selector, guard, first_guard, best, level, highest, default, label, first_new, s
    integer(int64) :: box, table
    type(statement_record) :: around
    call open_statement(around)
    stmt = node(n)%child
    selector = node(child_of_kind(stmt, r_selector))%child
    call open_address(box)
    call save_subscripts(selector)
    call write_kept_box(selector, node(n)%kind == r_select_type_construct, node(n)%kind /= r_select_type_construct)
    call add_plain(o_store, t_u64)
    table = -1
    if (node(n)%kind == r_select_type_construct) call keep_table(selector, box, table)
    call open_block(o_block)
    call open_construct(stmt, selection_name(stmt), depth, 0, 0)
    first_guard = node(stmt)%next
    first_new = labels + 1
    guard = first_guard
    default = 0
    highest = 0
    do while (guard > 0)
      if (is_guard(guard)) then
        labels = labels + 1
        if (is_default(guard)) then
          default = labels
        else if (node(guard)%kind == r_select_rank_case_stmt) then
          call compare_rank(guard, box, labels)
        else if (.not. is_class_guard(guard)) then
          call compare_type(guard, table, labels, .false.)
        else
          highest = max(highest, height_of(symbol(node(guard)%symbol)%type))
        end if
      end if
      guard = node(guard)%next
    end do
    do level = highest, 1, -1
      label = first_new - 1
      guard = first_guard
      do while (guard > 0)
        if (is_guard(guard)) then
          label = label + 1
          best = 0
          if (is_class_guard(guard) .and. .not. is_default(guard)) best = height_of(symbol(node(guard)%symbol)%type)
          if (best == level) call compare_type(guard, table, label, .true.)
        end if
        guard = node(guard)%next
      end do
    end do
    if (default > 0) call add(o_jump, t_none, default, 0_int64)
    if (default == 0) call branch(depth, .false.)
    label = first_new - 1
    guard = first_guard
    do while (guard > 0)
      if (is_guard(guard)) then
        if (label >= first_new) call branch(depth, .false.)
        label = label + 1
        call add(o_label, t_none, label, 0_int64)
        call name_guarded(node(guard)%symbol, box, is_default(guard), selector)
        s = node(guard)%symbol
        if (node(guard)%kind == r_select_rank_case_stmt .and. symbol(s)%rank > 0 .and. .not. symbol(s)%is_allocatable .and. &
            .not. symbol(s)%is_pointer) object(s)%lower = lower_is_one
      else if (node(guard)%kind == r_block) then
        call write_statements(guard)
      end if
      if (node(guard)%next == 0) call write_label(guard)
      guard = node(guard)%next
    end do
    loops = loops - 1
    call close_block()
    call close_statement(around)
  end subroutine write_type_selection

  function selection_name(stmt) result(name)         ! select type (x => a) begins with no name, but has one behind (
    integer, intent(in) :: stmt
    integer :: name
    name = construct_name(stmt)
    if (name == 0) return
    if (node(node(stmt)%child)%token /= node(stmt)%token) name = 0
  end function selection_name

  function is_guard(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == r_type_guard_stmt .or. node(n)%kind == r_select_rank_case_stmt
  end function is_guard

  function is_default(n) result(answer)              ! class default, rank default
    integer, intent(in) :: n
    logical :: answer
    answer = token(node(n)%token + 1)%value == w_default
  end function is_default

  function is_class_guard(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = token(node(n)%token)%value == w_class
  end function is_class_guard

  function height_of(type) result(height)            ! number of types that it extends, with itself
    integer, intent(in) :: type
    integer :: height, s
    height = 0
    s = types(type)%symbol
    do while (s > 0)
      height = height + 1
      s = symbol(s)%parent
    end do
  end function height_of

  ! The table of the dynamic type, which is the declared one if there is no object. table: place of its address
  subroutine keep_table(selector, box, table)
    integer, intent(in) :: selector
    integer(int64), intent(in) :: box
    integer(int64), intent(out) :: table
    logical :: can_be_missing
    integer :: name
    can_be_missing = .false.
    if (types(node(selector)%type)%is_class .and. types(node(selector)%type)%base == b_derived .and. &
        (node(selector)%kind == e_name .or. node(selector)%kind == e_member)) &
      can_be_missing = symbol(node(selector)%symbol)%is_allocatable .or. symbol(node(selector)%symbol)%is_pointer
    call open_address(table)
    if (can_be_missing) then
      call load_local(box, t_u64)
      call load_box_field(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call add_plain(o_if, t_u64)
    end if
    call load_local(box, t_u64)
    call load_box_field(dimension_place(node(selector)%rank + 1, 0), t_u64)
    if (can_be_missing) then
      call add_plain(o_else, t_none)
      call request_type(r_table, symbol(types(node(selector)%type)%symbol)%type, name)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_end, t_none)
    end if
    call add_plain(o_store, t_u64)
  end subroutine keep_table

  subroutine compare_type(guard, table, label, is_class)
    integer, intent(in) :: guard, label
    integer(int64), intent(in) :: table
    logical, intent(in) :: is_class
    integer(int64) :: own, base
    integer :: name, type
    type = symbol(node(guard)%symbol)%type
    call request_type(r_table, type, name)
    if (is_class) then
      call open_address(own)                         ! the test changes it
      call load_local(table, t_u64)
      call add_plain(o_store, t_u64)
      call open_address(base)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_store, t_u64)
      call write_extension_test(own, base, .true.)
    else
      call load_local(table, t_u64)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_equal, t_u64)
    end if
    call open_block(o_if)
    call add(o_jump, t_none, label, 0_int64)
    call close_block()
  end subroutine compare_type

  subroutine compare_rank(guard, box, label)
    integer, intent(in) :: guard, label
    integer(int64), intent(in) :: box
    integer :: rank
    rank = symbol(node(guard)%symbol)%rank
    if (symbol(node(guard)%symbol)%shape == a_assumed_size) rank = -1
    call load_local(box, t_u64)
    call add(o_call, t_i32, n_rank_or_star, 1_int64)
    call add_number(o_equal, t_i32, int(rank, int64))
    call open_block(o_if)
    call add(o_jump, t_none, label, 0_int64)
    call close_block()
  end subroutine compare_rank

  subroutine name_guarded(s, box, is_default, selector)          ! the name in a part of select type
    integer, intent(in) :: s, selector
    integer(int64), intent(in) :: box
    logical, intent(in) :: is_default
    integer(int64) :: place
    object(s)%unit = this_unit
    object(s)%length = -1
    object(s)%lower = -1
    object(s)%home = h_indirect
    object(s)%is_alias = .true.
    object(s)%is_box = symbol(s)%rank /= 0 .or. types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base == b_any .or. &
                       symbol(s)%is_allocatable .or. symbol(s)%is_pointer
    if (is_default .and. selector > 0) object(s)%is_box = object(s)%is_box .or. types(node(selector)%type)%is_class
    if (object(s)%is_box) then
      object(s)%place = box
      return
    end if
    call open_address(place)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    object(s)%place = place
    if (types(symbol(s)%type)%base /= b_character) return
    call open_address(place)
    call load_local(box, t_u64)
    call load_box_field(d_length, t_i32)
    call add_plain(o_store, t_i32)
    object(s)%length = place
  end subroutine name_guarded

  ! ------ Names of constructs

  function construct_name(n) result(name)            ! 0: none
    integer, intent(in) :: n
    integer :: name
    name = 0
    if (node(n)%child == 0) return
    if (node(node(n)%child)%kind == 0) name = token(node(node(n)%child)%token)%value
    if (name > 0 .and. token(node(node(n)%child)%token)%kind == k_integer) name = 0        ! do 10
  end function construct_name

  function behind_name(n) result(child)              ! the first part of a statement that is not the name of the construct
    integer, intent(in) :: n
    integer :: child
    child = node(n)%child
    if (child == 0) return
    if (node(child)%kind == 0) child = node(child)%next
  end function behind_name

  subroutine open_construct(n, name, exit_depth, cycle_depth, place)
    integer, intent(in) :: n, name, exit_depth, cycle_depth, place         ! place: scope with variables, 0: none
    if (loops == loop_limit) call reject(node(n)%token, 'too many constructs inside each other')
    loops = loops + 1
    loop_name(loops) = name
    loop_exit(loops) = exit_depth
    loop_cycle(loops) = cycle_depth
    loop_scope(loops) = place
    loop_first(loops) = n
    loop_ends(loops) = ends_place
  end subroutine open_construct

  subroutine free_blocks(last)
    integer, intent(in) :: last
    integer :: i
    do i = loops, last + 1, -1
      if (loop_scope(i) > 0) call free_variables(loop_scope(i))
      if (loop_ends(i) >= 0) call run_ends(loop_ends(i))
    end do
  end subroutine free_blocks

  subroutine leave(n, is_exit)                       ! exit or cycle, without a name the innermost loop
    integer, intent(in) :: n
    logical, intent(in) :: is_exit
    integer :: i, name
    name = construct_name(n)
    do i = loops, 1, -1
      if (name == 0 .and. loop_cycle(i) > 0 .or. name > 0 .and. loop_name(i) == name) exit
    end do
    if (i == 0) call reject(node(n)%token, 'not inside of such a construct')
    call free_blocks(i)
    if (is_exit) then
      call branch(loop_exit(i), .false.)
    else
      if (loop_cycle(i) == 0) call reject(node(n)%token, 'no loop')
      call branch(loop_cycle(i), .false.)
    end if
  end subroutine leave

  ! ------ select case. The value is stored, for a text its address and length. Single numbers and short ranges go into a
  ! switch, everything else is compared one after the other

  recursive subroutine write_selection(first)        ! select-case-stmt, case-stmt, block, case-stmt, block, ...
    integer, intent(in) :: first
    integer :: n, value, first_case, first_label, label, default, last
    integer(int64) :: place
    logical :: is_text
    type(statement_record) :: statement
    value = behind_name(first)
    call open_statement(statement)
    is_text = types(node(value)%type)%base == b_character
    if (is_text) is_text = .not. is_one_character(value)
    if (.not. is_text) is_text = has_long_case(first)
    if (is_wide(node(value)%type)) is_text = .true.  ! also compared one after the other
    call reserve_local(16_int64, 8, place)
    call store_selector(value, is_text, place)
    if (.not. is_text) call close_inside(statement)      ! a text can need its memory for the comparisons
    call open_block(o_block)
    call open_construct(first, construct_name(first), depth, 0, 0)
    first_case = cases + 1
    first_label = labels + 1
    default = 0
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        labels = labels + 1
        if (node(node(n)%child)%child == 0) default = labels
        if (.not. is_text) call list_cases(node(node(n)%child)%child, first_case, labels)
      end if
      n = node(n)%next
    end do
    if (cases >= first_case) call write_switch(first_case, place)
    label = first_label - 1
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        label = label + 1
        call compare_cases(node(node(n)%child)%child, is_text, place, node(value)%type, label)
      end if
      n = node(n)%next
    end do
    if (default > 0) call add(o_jump, t_none, default, 0_int64)
    if (default == 0) call branch(depth, .false.)
    label = first_label - 1
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == r_case_stmt) then
        if (label >= first_label) call branch(depth, .false.)
        label = label + 1
        call add(o_label, t_none, label, 0_int64)
      else if (node(n)%kind == r_block) then
        call write_statements(n)
      end if
      last = n
      n = node(n)%next
    end do
    call close_block()
    call write_label(last)
    if (is_text) call close_inside(statement)
    loops = loops - 1
  end subroutine write_selection

  ! A text of several characters, which can be greater than one character, or a number like transfer(1.0, 1)
  function has_long_case(first) result(answer)
    integer, intent(in) :: first
    logical :: answer
    integer :: n, range, a, b
    answer = .false.
    n = node(first)%next
    do while (n > 0 .and. .not. answer)
      if (node(n)%kind == r_case_stmt) then
        range = node(node(n)%child)%child
        do while (range > 0)
          call find_limits(range, a, b)
          if (a > 0) then
            if (is_long_case(a)) answer = .true.
          end if
          if (b > 0) then
            if (is_long_case(b)) answer = .true.
          end if
          range = node(range)%next
        end do
      end if
      n = node(n)%next
    end do
  end function has_long_case

  function is_long_case(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    logical :: is_known
    integer(int64) :: value
    answer = .false.
    if (types(node(n)%type)%base == b_character) then
      answer = types(node(n)%type)%length > 1
    else if (types(node(n)%type)%base == b_integer) then
      call find_value(n, value, is_known)
      answer = .not. is_known
    end if
  end function is_long_case

  subroutine store_selector(value, is_text, place)
    integer, intent(in) :: value
    logical, intent(in) :: is_text
    integer(int64), intent(in) :: place
    if (is_wide(node(value)%type)) then
      call add(o_local, t_none, 0, place)
      call write_as(value, ir_type(node(value)%type))
      call add_plain(o_store, ir_type(node(value)%type))
      return
    end if
    if (is_text .and. types(node(value)%type)%base == b_character) then
      call store_text(value, place)
      return
    end if
    call add(o_local, t_none, 0, place)
    if (types(node(value)%type)%base == b_character) then
      call write_character(value)
      call convert(character_type(value), t_i64)
    else
      call write_as(value, t_i64)
    end if
    call add_plain(o_store, t_i64)
  end subroutine store_selector

  subroutine write_switch(first_case, place)
    integer, intent(in) :: first_case
    integer(int64), intent(in) :: place
    integer :: i
    call load_local(place, t_i64)
    call add(o_switch, t_none, 0, int(cases - first_case + 1, int64))
    do i = first_case, cases
      call add(o_case, t_none, case_label(i), case_number(i))
    end do
    cases = first_case - 1
  end subroutine write_switch

  subroutine find_bounds(range, low, high, has_low, has_high)    ! of a case that is no longer text
    integer, intent(in) :: range
    integer(int64), intent(out) :: low, high
    logical, intent(out) :: has_low, has_high
    integer :: a, b
    call find_limits(range, a, b)
    low = 0
    high = 0
    has_low = a > 0
    has_high = b > 0
    if (has_low) call find_case_number(a, low)
    if (has_high) call find_case_number(b, high)
  end subroutine find_bounds

  subroutine find_limits(range, a, b)                ! 0: open at this end. One value alone is both
    integer, intent(in) :: range
    integer, intent(out) :: a, b
    a = node(range)%child
    b = a
    if (node(range)%kind == r_case_value) return
    if (node(a)%next > 0) then
      b = node(a)%next
    else if (node(range)%token == node(a)%token) then            ! a:
      b = 0
    else                                             ! :b
      a = 0
    end if
    if (a > 0) a = node(a)%child
    if (b > 0) b = node(b)%child
  end subroutine find_limits

  recursive subroutine find_case_number(n, value)
    integer, intent(in) :: n
    integer(int64), intent(out) :: value
    logical :: is_known
    integer :: at, code
    is_known = .true.
    value = 0
    if (types(node(n)%type)%base /= b_character) then
      call find_value(n, value, is_known)
    else if (types(node(n)%type)%length == 0) then   ! filled with a space
      value = 32
    else if (.not. is_one_character(n)) then
      call reject(node(n)%token, 'needs one character')
    else if (node(n)%kind == e_literal) then
      at = 0
      call next_character(node(n)%token, types(node(n)%type)%kind, at, code)
      value = code
    else if (node(n)%kind == e_name) then
      call find_case_number(symbol(node(n)%symbol)%start, value)
    else if (node(n)%kind == e_member) then
      call find_start(n, at)
      if (at == 0) call reject(node(n)%token, 'has to be constant')
      call find_case_number(at, value)
    else
      call find_character(n, 1, code)
      value = code
      is_known = code >= 0
    end if
    if (.not. is_known) call reject(node(n)%token, 'has to be constant')
  end subroutine find_case_number

  subroutine list_cases(first, first_case, label)    ! in the order of the numbers
    integer, intent(in) :: first, first_case, label
    integer(int64) :: low, high, number
    logical :: has_low, has_high
    integer :: range, i
    range = first
    do while (range > 0)
      call find_bounds(range, low, high, has_low, has_high)
      if (has_low .and. has_high .and. high - low < range_limit) then
        do number = low, high
          if (cases == case_limit) call reject(node(range)%token, 'too many cases')
          i = cases
          do while (i >= first_case)
            if (case_number(i) < number) exit
            if (case_number(i) == number) call reject(node(range)%token, 'this case occurs twice')
            case_number(i + 1) = case_number(i)
            case_label(i + 1) = case_label(i)
            i = i - 1
          end do
          cases = cases + 1
          case_number(i + 1) = number
          case_label(i + 1) = label
        end do
      end if
      range = node(range)%next
    end do
  end subroutine list_cases

  subroutine compare_cases(first, is_text, place, type, label)
    integer, intent(in) :: first, type, label        ! type: of the value
    logical, intent(in) :: is_text
    integer(int64), intent(in) :: place
    integer(int64) :: low, high
    logical :: has_low, has_high
    integer :: range
    range = first
    do while (range > 0)
      if (is_text) then
        call compare_text_case(range, place, type)
      else
        call find_bounds(range, low, high, has_low, has_high)
        if (has_low .and. has_high .and. high - low < range_limit) then
          range = node(range)%next
          cycle
        end if
        call add(o_constant, t_i32, 0, 1_int64)
        if (has_low) call compare_number(place, o_greater_equal, low)
        if (has_high) call compare_number(place, o_less_equal, high)
      end if
      call open_block(o_if)
      call add(o_jump, t_none, label, 0_int64)
      call close_block()
      range = node(range)%next
    end do
  end subroutine compare_cases

  subroutine compare_number(place, operation, bound)             ! and with the condition before it
    integer(int64), intent(in) :: place, bound
    integer, intent(in) :: operation
    call load_local(place, t_i64)
    call add_number(operation, t_i64, bound)
    call add_plain(o_and, t_i32)
  end subroutine compare_number

  subroutine compare_text_case(range, place, type)
    integer, intent(in) :: range, type
    integer(int64), intent(in) :: place
    integer :: a, b
    call find_limits(range, a, b)
    if (a == b) then
      call compare_text(a, place, type, o_equal)
      return
    end if
    call add(o_constant, t_i32, 0, 1_int64)
    if (a > 0) then
      call compare_text(a, place, type, o_greater_equal)
      call add_plain(o_and, t_i32)
    end if
    if (b > 0) then
      call compare_text(b, place, type, o_less_equal)
      call add_plain(o_and, t_i32)
    end if
  end subroutine compare_text_case

  subroutine compare_text(n, place, type, operation) ! or a number
    integer, intent(in) :: n, type, operation
    integer(int64), intent(in) :: place
    integer :: number
    if (types(type)%base /= b_character) then
      number = t_i64
      if (is_wide(type)) number = ir_type(type)
      call load_local(place, number)
      call write_as(n, number)
      call add_plain(operation, number)
      return
    end if
    call write_text(n)
    call load_local(place, t_u64)
    call load_local(place + 8, t_i32)
    call call_comparison(n)
    call add_number(operation, t_i32, 0_int64)
  end subroutine compare_text

end module fortran_output
