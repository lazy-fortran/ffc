! Directives of OpenMP, apart from the statements in them: the variables that a construct has for itself, the shares of a loop
! and the calls of ffc_rt_threads.
module directive_output
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: spelling, token
  use names, only: enter_text
  use messages, only: reject
  use tree, only: node, e_name, e_empty, e_section, child_of_kind
  use array_sizes, only: part
  use constant_values, only: find_value
  use intrinsics, only: i_lbound
  use rule_numbers, only: r_directive_clause, r_directive_construct, r_directive_private, r_block, r_do_construct, r_loop_control, &
                          r_concurrent_header
  use symbols, only: symbol, symbols_used, is_class_type, types, scope, entry, b_integer, s_component
  use directive_constructs, only: clause_of, d_parallel, d_do, d_sections, d_simd, d_tile, d_loop, d_distribute, &
                                  k_schedule, k_collapse, k_ordered, k_copyprivate, k_linear, k_teams, k_limit, k_lastprivate
  use directive_meaning, only: f_private, f_copyin, f_copyprivate, f_first, f_last, f_linear, f_loop, f_reduction
  use ir, only: t_none, t_i32, t_i64, t_u64, o_constant, o_local, o_load, o_store, o_add, o_subtract, o_multiply, &
                o_divide, o_less, o_less_equal, o_greater, o_greater_equal, o_equal, o_not_equal, o_and, o_call, o_if, &
                o_else, o_end, o_block, o_loop, o_copy_memory, o_procedure_address, o_address
  use ir_writer, only: add, add_plain, add_number, reserve_local, load_local, set_local, change_local, open_block, &
                       close_block, branch, depth, open_counted_loop, close_counted_loop
  use fortran_layout, only: object, h_local, h_indirect, h_none, h_data, variable_bytes, bytes_of, is_text, has_start, &
                            closure_bytes, new_name, write_spelling, dimension_place, d_address, d_length, d_lower, d_extent, &
                            d_stride, ir_type, has_allocatable
  use fortran_values, only: this_unit, write_home, write_as, write_box, copy_outer_box, write_bound, open_bounds, &
                            write_symbol_length, &
                            open_address, clear, write_presence, convert, statement_record, open_statement, close_statement, &
                            close_inside, &
                            open_placement, take_placed, load_box_field, add_offset, request_type, r_copy, n_element, &
                            write_box_count
  use fortran_objects, only: renew_components, write_bytes_of_box
  use fortran_variables, only: open_variable, write_variable_bytes, is_far, start_class
  implicit none
  private
  public :: open_threads, open_own, open_alias, call_threads, write_region_closure, loop_nest, find_loop, open_shares, &
            close_shares, open_parts, open_iterations, close_iterations, close_parts, set_loop_variables, set_last_variables, &
            write_first_of_all, is_within, has_both, &
            write_iteration_of, begin_shares, schedule_kind, linear_limit, is_loop_variable
  public :: n_barrier, n_keep_order, n_begin_loop, n_end_loop, n_begin_iteration, n_end_iteration, n_begin_ordered, n_end_ordered, &
            n_post, n_wait_for, n_begin_single, n_offer, n_offered, n_begin_critical, n_end_critical, n_begin_exclusive, &
            n_end_exclusive, n_run_team, n_thread_number, n_set_team, n_is_first_team, n_enter_task, n_leave_task, &
            n_report_error, n_share_task, n_run_rounds, n_begin_rounds, n_begin_turn, n_end_turn, begin_teams, last_part

  integer :: n_keep_order, n_barrier, n_begin_loop, n_next_part, n_end_loop, n_begin_iteration, n_end_iteration, &
             n_begin_ordered, n_end_ordered, n_post, n_wait_for, n_begin_single, n_offer, n_offered, n_begin_critical, &
             n_end_critical, n_begin_exclusive, n_end_exclusive, n_run_team, n_thread_number, n_begin_distribute, n_set_team, &
             n_is_first_team, n_enter_task, n_leave_task, n_report_error, n_share_task, n_run_rounds, n_begin_rounds, &
             n_begin_turn, n_end_turn
  integer :: w_static, w_dynamic, w_guided, w_auto, w_runtime

  ! Loops whose iterations are divided. The number of an iteration counts through all of them, the innermost one first
  integer, parameter :: nest_limit = 15, linear_limit = 30
  type :: loop_nest
    integer :: count                                 ! 0: no loop that can be divided
    integer :: loop(nest_limit)                      ! nodes
    integer :: variable(nest_limit)                  ! symbols
    integer(int64) :: first(nest_limit), step(nest_limit), rounds(nest_limit)        ! places of i64
    integer(int64) :: total
    integer(int64) :: linear_step(linear_limit)      ! of the variables with linear, in their order
    integer(int64) :: linear_first(linear_limit)     ! their values outside, which the last thread changes
    integer(int64) :: linear_place(linear_limit)     ! of arrays: the address, linear_first has that of the copy
    integer(int64) :: linear_bytes(linear_limit)
    integer(int64) :: share_first, share_last        ! the iterations for this thread at the moment
    integer(int64) :: at                             ! the present one
    integer :: rest                                  ! loops that ordered counts
    integer(int64) :: is_last                        ! i32: this thread has had the last iteration
  end type loop_nest

contains

  subroutine open_threads()                          ! before the tokens are read
    call enter_text(spelling, 'ffc_rt_threads.run_team', n_run_team)
    call enter_text(spelling, 'ffc_rt_threads.run_rounds', n_run_rounds)
    call enter_text(spelling, 'ffc_rt_threads.begin_rounds', n_begin_rounds)
    call enter_text(spelling, 'ffc_rt_threads.begin_turn', n_begin_turn)
    call enter_text(spelling, 'ffc_rt_threads.end_turn', n_end_turn)
    call enter_text(spelling, 'ffc_rt_threads.barrier', n_barrier)
    call enter_text(spelling, 'ffc_rt_threads.keep_order', n_keep_order)
    call enter_text(spelling, 'ffc_rt_threads.thread_number', n_thread_number)
    call enter_text(spelling, 'ffc_rt_threads.begin_loop', n_begin_loop)
    call enter_text(spelling, 'ffc_rt_threads.next_part', n_next_part)
    call enter_text(spelling, 'ffc_rt_threads.end_loop', n_end_loop)
    call enter_text(spelling, 'ffc_rt_threads.begin_iteration', n_begin_iteration)
    call enter_text(spelling, 'ffc_rt_threads.end_iteration', n_end_iteration)
    call enter_text(spelling, 'ffc_rt_threads.begin_ordered', n_begin_ordered)
    call enter_text(spelling, 'ffc_rt_threads.end_ordered', n_end_ordered)
    call enter_text(spelling, 'ffc_rt_threads.post', n_post)
    call enter_text(spelling, 'ffc_rt_threads.wait_for', n_wait_for)
    call enter_text(spelling, 'ffc_rt_threads.begin_single', n_begin_single)
    call enter_text(spelling, 'ffc_rt_threads.offer', n_offer)
    call enter_text(spelling, 'ffc_rt_threads.offered', n_offered)
    call enter_text(spelling, 'ffc_rt_threads.begin_critical', n_begin_critical)
    call enter_text(spelling, 'ffc_rt_threads.end_critical', n_end_critical)
    call enter_text(spelling, 'ffc_rt_threads.begin_exclusive', n_begin_exclusive)
    call enter_text(spelling, 'ffc_rt_threads.end_exclusive', n_end_exclusive)
    call enter_text(spelling, 'ffc_rt_threads.begin_distribute', n_begin_distribute)
    call enter_text(spelling, 'ffc_rt_threads.set_team', n_set_team)
    call enter_text(spelling, 'ffc_rt_threads.is_first_team', n_is_first_team)
    call enter_text(spelling, 'ffc_rt_threads.enter_task', n_enter_task)
    call enter_text(spelling, 'ffc_rt_threads.leave_task', n_leave_task)
    call enter_text(spelling, 'ffc_rt_threads.report_error', n_report_error)
    call enter_text(spelling, 'ffc_rt_threads.share_task', n_share_task)
    call enter_text(spelling, 'static', w_static)
    call enter_text(spelling, 'dynamic', w_dynamic)
    call enter_text(spelling, 'guided', w_guided)
    call enter_text(spelling, 'auto', w_auto)
    call enter_text(spelling, 'runtime', w_runtime)
  end subroutine open_threads

  subroutine call_threads(name)                      ! a subroutine without arguments
    integer, intent(in) :: name
    call add(o_call, t_none, name, 0_int64)
  end subroutine call_threads

  subroutine write_region_closure(name, place)       ! the region as a procedure within this one
    integer, intent(out) :: name
    integer(int64), intent(out) :: place
    call new_name(name)
    call reserve_local(closure_bytes, 8, place)
    call add(o_local, t_none, 0, place)
    call add(o_procedure_address, t_none, name, 0_int64)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, place + 8)
    call add(o_local, t_none, 0, 0_int64)
    call add_plain(o_store, t_u64)
  end subroutine write_region_closure

  subroutine begin_teams(n, count, limit)            ! places of i64: the number of teams, the limit for the threads or 0
    integer, intent(in) :: n
    integer(int64), intent(out) :: count, limit
    integer :: c
    call open_address(count)
    c = clause_of(n, k_teams)
    if (c > 0) call write_as(node(c)%child, t_i64)
    if (c == 0) call add(o_constant, t_i64, 0, 1_int64)
    call add_plain(o_store, t_i64)
    call open_address(limit)
    c = clause_of(n, k_limit)
    if (c > 0) call write_as(node(c)%child, t_i64)
    if (c == 0) call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_store, t_i64)
  end subroutine begin_teams

  function last_part(p) result(part)                 ! of a private variable: the statement for the last value
    integer, intent(in) :: p
    integer :: part
    part = node(p)%child
    do while (node(part)%next > 0)
      part = node(part)%next
    end do
  end function last_part

  function has_first_value(p) result(answer)         ! there is a statement before that for the last value
    integer, intent(in) :: p
    logical :: answer
    integer :: part
    answer = .false.
    part = node(node(p)%child)%next
    if (part == 0) return
    do while (node(part)%next > 0)
      if (node(part)%kind /= e_empty) answer = .true.
      part = node(part)%next
    end do
  end function has_first_value

  ! ------ Variables of a construct

  subroutine open_own(p)                             ! p: r_directive_private. Memory like that of the variable outside
    integer, intent(in) :: p
    integer :: own, outer, s
    logical :: is_section
    type(statement_record) :: around
    own = node(p)%symbol
    outer = node(p)%child
    is_section = node(outer)%kind /= e_name
    if (is_section) call open_section(p)
    s = node(outer)%symbol
    if (is_section) s = node(p)%rank
    call open_statement(around)
    if (symbol(own)%is_procedure) then
      call open_variable(own)
    else if (object(own)%is_box) then
      call open_own_box(own, s, outer, is_section, has_first_value(p))
    else if (is_far(own)) then
      call copy_length(own, s)
      object(own)%unit = this_unit
      object(own)%home = h_indirect
      call open_address(object(own)%place)
      call open_placement(symbol(own)%alignment, symbol(own)%allocator)
      call write_variable_bytes(own)
      call take_placed(own)
      call add_plain(o_store, t_i64)
      if (has_start(symbol(own)%type)) call renew_components(own)
    else
      call open_variable(own)
    end if
    if ((node(p)%type == f_reduction .or. iand(node(p)%type, f_private + f_last) > 0 .and. .not. has_first_value(p)) .and. &
        .not. is_section .and. &
        .not. symbol(own)%is_pointer .and. .not. symbol(own)%is_procedure .and. .not. is_class_type((symbol(own)%type))) then
      if (has_allocatable(symbol(own)%type)) call copy_allocations(own, outer)
    end if
    if (symbol(own)%is_address) call open_pointees(own, s)
    call close_statement(around)
  end subroutine open_own

  subroutine open_pointees(own, p)                   ! pointer (p, a): a with the bounds that it has outside, at the address in the own p
    integer, intent(in) :: own, p
    integer :: a, outside
    do a = 1, symbols_used
      if (symbol(a)%address /= own) cycle
      do outside = 1, a - 1
        if (symbol(outside)%address == p .and. symbol(outside)%name == symbol(a)%name) exit
      end do
      if (outside == a) cycle
      call copy_length(a, outside)
      if (.not. object(a)%is_box) cycle
      object(a)%unit = this_unit
      object(a)%home = h_local
      object(a)%lower = -1
      call reserve_local(variable_bytes(a), 8, object(a)%place)
      call copy_outer_box(outside, object(a)%place, variable_bytes(a))
    end do
  end subroutine open_pointees

  ! What is allocated in the variable outside is allocated in this one too, its other components have their first values
  subroutine copy_allocations(own, outer)
    integer, intent(in) :: own, outer
    integer(int64) :: box, count, source, target, copy, from
    integer :: name
    call open_address(box)
    call write_box(outer, .false.)
    call add_plain(o_store, t_u64)
    call open_address(target)
    call write_home(own)
    if (object(own)%is_box) call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call open_address(count)
    call write_box_count(box, node(outer)%rank)
    call add_plain(o_store, t_i64)
    call open_address(source)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
    call reserve_local(bytes_of(symbol(own)%type), 16, copy)
    call open_address(from)
    call add(o_local, t_none, 0, copy)
    call add_plain(o_store, t_u64)
    call request_type(r_copy, symbol(own)%type, name)
    call open_counted_loop(count)
    call add(o_local, t_none, 0, copy)
    call load_local(source, t_i64)
    call load_local(box, t_u64)
    call add(o_call, t_i64, n_element, 2_int64)
    call add(o_call, t_none, name, 2_int64)
    call take_allocations(symbol(own)%type, from, target)
    call change_local(source, t_u64, o_add, 1_int64)
    call change_local(target, t_u64, o_add, bytes_of(symbol(own)%type))
    call close_counted_loop(count)
    call close_block()
  end subroutine copy_allocations

  recursive subroutine take_allocations(type, from, to)          ! the allocatable components of an object, nothing else
    integer, intent(in) :: type
    integer(int64), intent(in) :: from, to           ! places of the addresses
    integer(int64) :: source, target, rest
    integer :: e, s
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      s = entry(e)%symbol
      e = entry(e)%next
      if (symbol(s)%kind /= s_component .or. symbol(s)%is_pointer .or. symbol(s)%is_procedure) cycle
      if (.not. symbol(s)%is_allocatable .and. .not. has_allocatable(symbol(s)%type)) cycle
      call open_address(source)
      call load_local(from, t_u64)
      call add_offset(symbol(s)%place)
      call add_plain(o_store, t_u64)
      call open_address(target)
      call load_local(to, t_u64)
      call add_offset(symbol(s)%place)
      call add_plain(o_store, t_u64)
      if (symbol(s)%is_allocatable) then
        call load_local(target, t_u64)
        call load_local(source, t_u64)
        call add(o_constant, t_u64, 0, variable_bytes(s))
        call add_plain(o_copy_memory, t_none)
      else
        call reserve_local(8_int64, 8, rest)
        call set_local(rest, t_i64, symbol(s)%elements)
        call open_counted_loop(rest)
        call take_allocations(symbol(s)%type, source, target)
        call change_local(source, t_u64, o_add, bytes_of(symbol(s)%type))
        call change_local(target, t_u64, o_add, bytes_of(symbol(s)%type))
        call close_counted_loop(rest)
      end if
    end do
  end subroutine take_allocations

  subroutine copy_length(own, s)                     ! of a text, if only the run knows it
    integer, intent(in) :: own, s
    integer(int64) :: place
    object(own)%length = -1
    if (.not. is_text(s) .or. symbol(s)%is_allocatable .or. symbol(s)%is_pointer) return
    if (types(symbol(s)%type)%length >= 0) return
    call open_address(place)
    call write_symbol_length(s)
    call add_plain(o_store, t_i32)
    object(own)%length = place
  end subroutine copy_length

  subroutine open_section(p)                         ! a(1:n) in a reduction: a box for the part of the variable outside
    integer, intent(in) :: p
    integer :: s
    s = node(p)%rank
    object(s)%unit = this_unit
    object(s)%home = h_indirect
    object(s)%length = -1
    object(s)%lower = -1
    object(s)%is_box = .true.
    call open_address(object(s)%place)
    call write_box((node(p)%child), .false.)
    call add_plain(o_store, t_u64)
  end subroutine open_section

  subroutine open_own_box(own, s, outer, is_section, has_first)
    integer, intent(in) :: own, s, outer
    logical, intent(in) :: is_section, has_first
    integer(int64) :: box
    logical :: is_optional
    call copy_length(own, s)
    object(own)%unit = this_unit
    object(own)%home = h_local
    object(own)%lower = -1
    call reserve_local(variable_bytes(own), 8, box)
    object(own)%place = box
    is_optional = symbol(s)%is_optional
    if (is_optional) then
      call clear(box, variable_bytes(own))
      call write_presence(s)
      call open_block(o_if)
    end if
    call copy_box(own, s, outer, is_section, has_first, box)
    if (is_optional) call close_block()
  end subroutine open_own_box

  subroutine copy_box(own, s, outer, is_section, has_first, box) ! and new memory for its elements
    integer, intent(in) :: own, s, outer
    logical, intent(in) :: is_section, has_first
    integer(int64), intent(in) :: box
    integer(int64) :: bounds
    integer :: k, subscript
    call copy_outer_box(s, box, variable_bytes(own))
    if (symbol(own)%is_pointer) return
    if (types(symbol(own)%type)%is_class .and. has_first) then   ! allocated with this value
      call add(o_local, t_none, 0, box)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
      return
    end if
    if (symbol(own)%is_allocatable) then
      call load_local(box, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
    else if (is_section) then
      subscript = node(node(outer)%child)%next
      call open_bounds((node(outer)%child), bounds)
      do k = 1, symbol(own)%rank
        call add(o_local, t_none, 0, box + dimension_place(k, d_lower))
        if (node(subscript)%kind /= e_section) call reject(node(subscript)%token, 'not supported here')
        if (node(node(subscript)%child)%kind == e_empty) then
          call write_bound((node(outer)%child), bounds, k, i_lbound)
        else
          call write_as(node(subscript)%child, t_i64)
        end if
        call add_plain(o_store, t_i64)
        subscript = node(subscript)%next
      end do
    else if (symbol(own)%rank > 0) then
      call open_bounds(outer, bounds)
      do k = 1, symbol(own)%rank
        call add(o_local, t_none, 0, box + dimension_place(k, d_lower))
        call write_bound(outer, bounds, k, i_lbound)
        call add_plain(o_store, t_i64)
      end do
    end if
    do k = 1, symbol(own)%rank                       ! without gaps
      call add(o_local, t_none, 0, box + dimension_place(k, d_stride))
      if (k == 1) then
        call load_local(box + d_length, t_i64)
      else
        call load_local(box + dimension_place(k - 1, d_stride), t_i64)
        call load_local(box + dimension_place(k - 1, d_extent), t_i64)
        call add_plain(o_multiply, t_i64)
      end if
      call add_plain(o_store, t_i64)
    end do
    call add(o_local, t_none, 0, box)
    call open_placement(symbol(own)%alignment, symbol(own)%allocator)
    call write_bytes_of_box(box, symbol(own)%rank)
    call take_placed(own)
    call add_plain(o_store, t_i64)
    if (types(symbol(own)%type)%is_class) then
      call start_class(own)
    else if (has_start(symbol(own)%type)) then
      call renew_components(own)
    end if
    if (symbol(own)%is_allocatable) call close_block()
  end subroutine copy_box

  ! The variable s of another thread, whose address is on the stack
  subroutine open_alias(p, place)
    integer, intent(in) :: p
    integer(int64), intent(in) :: place              ! where its address stands
    integer :: own, s
    own = node(p)%symbol
    s = node(node(p)%child)%symbol
    object(own) = object(s)
    object(own)%unit = this_unit
    object(own)%home = h_indirect
    object(own)%place = place
    object(own)%lower = -1
    call copy_length(own, s)
  end subroutine open_alias

  ! A first value or what is allocated comes from the variable outside, which also gets a last value or a sum: this has to
  ! wait until all threads have read it
  function has_both(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: p, part, outer
    answer = .false.
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type /= f_copyin .and. node(p)%type /= f_copyprivate) then
        if (node(last_part(p))%kind /= e_empty) then
          outer = node(node(p)%child)%symbol
          if (outer > 0) then
            if (has_allocatable(symbol(outer)%type)) answer = .true.
            if (symbol(outer)%is_allocatable .and. iand(node(p)%type, f_last) > 0) answer = .true.
          end if
          part = node(node(p)%child)%next
          do while (node(part)%next > 0)
            if (uses_symbol(part, outer)) answer = .true.
            part = node(part)%next
          end do
        end if
      end if
      p = node(p)%next
    end do
  end function has_both

  subroutine write_first_of_all(name)                ! i32: this thread is the one for a single construct
    integer, intent(in) :: name
    call add(o_call, t_i32, name, 0_int64)
  end subroutine write_first_of_all

  function is_within(n, code) result(answer)         ! n stands directly in such a construct
    integer, intent(in) :: n, code
    logical :: answer
    integer :: place
    answer = .false.
    place = scope(node(n)%symbol)%outer
    do while (place > 0)
      if (scope(place)%region > 0) then
        answer = scope(place)%region == code
        return
      end if
      if (.not. scope(place)%is_block) return
      place = scope(place)%outer
    end do
  end function is_within

  ! ------ The iterations of loops

  ! From the construct n to the loop in it. Constructs between them, such as simd, are chain(1:links)
  subroutine find_loop(n, chain, links, loop)
    integer, intent(in) :: n
    integer, intent(inout) :: chain(:)
    integer, intent(out) :: links, loop
    integer :: at
    links = 0
    loop = child_of_kind(n, r_block)
    if (loop == 0) return
    loop = node(loop)%child
    do while (loop > 0)
      if (node(loop)%kind /= r_directive_construct) exit
      if (node(loop)%type /= d_simd .and. node(loop)%type /= d_tile .and. node(loop)%type /= d_loop) then
        loop = 0
        return
      end if
      if (links == size(chain)) call reject(node(loop)%token, 'too many constructs inside each other')
      links = links + 1
      chain(links) = loop
      at = child_of_kind(loop, r_block)
      loop = 0
      if (at > 0) loop = node(at)%child
    end do
    if (loop == 0) return
    if (node(loop)%kind /= r_do_construct) loop = 0
    if (loop == 0) return
    if (control_of(loop) == 0) loop = 0
  end subroutine find_loop

  function control_of(loop) result(control)          ! 0: no loop over integers
    integer, intent(in) :: loop
    integer :: control
    control = child_of_kind(node(loop)%child, r_loop_control)
    if (control == 0) return
    if (child_of_kind(control, r_concurrent_header) > 0) then
      control = 0
    else if (node(node(control)%child)%next == 0) then
      control = 0
    else if (types(node(node(control)%child)%type)%base /= b_integer) then
      control = 0
    end if
  end function control_of

  ! The loops for collapse, as far as they are nothing but loops in each other and their limits do not depend on each other. With
  ! fewer of them each thread gets larger pieces, but the result is the same
  subroutine begin_shares(n, loop, nest)
    integer, intent(in) :: n, loop
    type(loop_nest), intent(inout) :: nest
    integer :: c, wanted, next, k, inner
    integer(int64) :: value
    logical :: is_known, is_same
    type(statement_record) :: around
    c = clause_of(n, k_collapse)
    wanted = 1
    if (c > 0) wanted = min(node(c)%rank, nest_limit)
    nest%count = 1
    nest%loop(1) = loop
    nest%variable(1) = node(node(control_of(loop))%child)%symbol
    do while (nest%count < wanted)
      inner = child_of_kind(nest%loop(nest%count), r_block)
      if (inner == 0) exit
      next = node(inner)%child
      if (next == 0) exit
      if (node(next)%kind /= r_do_construct .or. node(next)%next > 0) exit
      if (control_of(next) == 0) exit
      is_same = .false.
      do k = 1, nest%count
        if (uses_symbol(control_of(next), nest%variable(k))) is_same = .true.
      end do
      if (is_same) exit
      nest%count = nest%count + 1
      nest%loop(nest%count) = next
      nest%variable(nest%count) = node(node(control_of(next))%child)%symbol
    end do
    call open_statement(around)
    do k = 1, nest%count
      c = control_of(nest%loop(k))
      call open_address(nest%first(k))
      call write_as(part(c, 2), t_i64)
      call add_plain(o_store, t_i64)
      call open_address(nest%step(k))
      if (part(c, 4) > 0) then
        call find_value(part(c, 4), value, is_known)
        if (is_known .and. value == 0) call reject(node(part(c, 4))%token, 'the step is 0')
        call write_as(part(c, 4), t_i64)
      else
        call add(o_constant, t_i64, 0, 1_int64)
      end if
      call add_plain(o_store, t_i64)
      call open_address(nest%rounds(k))
      call write_as(part(c, 3), t_i64)
      call load_local(nest%first(k), t_i64)
      call add_plain(o_subtract, t_i64)
      call load_local(nest%step(k), t_i64)
      call add_plain(o_add, t_i64)
      call load_local(nest%step(k), t_i64)
      call add_plain(o_divide, t_i64)
      call add_plain(o_store, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_number(o_less, t_i64, 0_int64)
      call open_block(o_if)
      call set_local(nest%rounds(k), t_i64, 0_int64)
      call close_block()
    end do
    call open_address(nest%total)
    do k = 1, nest%count
      call load_local(nest%rounds(k), t_i64)
      if (k > 1) call add_plain(o_multiply, t_i64)
    end do
    call add_plain(o_store, t_i64)
    call close_inside(around)                        ! results of functions live until the loop has ended
  end subroutine begin_shares

  function is_loop_variable(nest, s) result(answer)
    type(loop_nest), intent(in) :: nest
    integer, intent(in) :: s
    logical :: answer
    integer :: k
    answer = .false.
    do k = 1, nest%count
      if (nest%variable(k) == s) answer = .true.
    end do
  end function is_loop_variable

  recursive function uses_symbol(n, s) result(answer)
    integer, intent(in) :: n, s
    logical :: answer
    integer :: child
    answer = node(n)%kind == e_name .and. node(n)%symbol == s
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      answer = uses_symbol(child, s)
      child = node(child)%next
    end do
  end function uses_symbol

  function has_conditional(n) result(answer)         ! lastprivate (conditional: a). One thread runs the loop, so its value is the last one
    integer, intent(in) :: n
    logical :: answer
    integer :: c
    answer = .false.
    c = node(n)%child
    do while (c > 0)
      if (node(c)%kind == r_directive_clause .and. node(c)%type == k_lastprivate .and. node(c)%rank > 0) answer = .true.
      c = node(c)%next
    end do
  end function has_conditional

  function schedule_kind(n) result(kind)             ! as in ffc_rt_threads
    integer, intent(in) :: n
    integer :: kind, c, name
    kind = 1
    if (has_conditional(n)) return
    c = clause_of(n, k_schedule)
    if (c == 0) return
    name = token(node(c)%rank)%value
    kind = 0
    if (name == w_static) kind = 1
    if (name == w_dynamic) kind = 2
    if (name == w_guided) kind = 3
    if (name == w_auto) kind = 4
    if (name == w_runtime) kind = 5
    if (kind == 0) call reject(node(c)%rank, 'no kind of schedule')
  end function schedule_kind

  ! The loops over the shares of this thread and over the iterations of a share. nest%total is there. kind = 0: teams divide it
  subroutine open_shares(n, nest, kind)
    integer, intent(in) :: n, kind
    type(loop_nest), intent(inout) :: nest
    integer :: c
    type(statement_record) :: around
    c = clause_of(n, k_ordered)
    call open_statement(around)
    if (kind == 0) then
      call load_local(nest%total, t_i64)
      call add(o_call, t_none, n_begin_distribute, 1_int64)
      call close_statement(around)
      call open_rounds(nest)
      return
    end if
    if (c > 0) then
      call add(o_constant, t_i32, 0, int(min(node(c)%rank, 1), int64))
      call add(o_constant, t_i32, 0, 1_int64)
    else
      call add(o_constant, t_i32, 0, 0_int64)
      call add(o_constant, t_i32, 0, 0_int64)
    end if
    c = clause_of(n, k_schedule)
    if (c > 0) c = node(c)%child
    if (has_conditional(n)) then
      call load_local(nest%total, t_i64)
    else if (c > 0) then
      call write_as(c, t_i64)
    else
      call add(o_constant, t_i64, 0, 0_int64)
    end if
    call add(o_constant, t_i32, 0, int(kind, int64))
    call load_local(nest%total, t_i64)
    call add(o_call, t_none, n_begin_loop, 5_int64)
    call close_statement(around)
    call open_rounds(nest)
  end subroutine open_shares

  subroutine open_rounds(nest)
    type(loop_nest), intent(inout) :: nest
    call open_parts(nest)
    call open_iterations(nest)
  end subroutine open_rounds

  subroutine open_parts(nest)                        ! the loop over the shares of this thread
    type(loop_nest), intent(inout) :: nest
    call reserve_local(8_int64, 8, nest%is_last)
    call set_local(nest%is_last, t_i32, 0_int64)
    call reserve_local(8_int64, 8, nest%share_first)
    call reserve_local(8_int64, 8, nest%share_last)
    call reserve_local(8_int64, 8, nest%at)
    call open_block(o_block)
    call open_block(o_loop)
    call add(o_local, t_none, 0, nest%share_last)
    call add(o_local, t_none, 0, nest%share_first)
    call add(o_call, t_none, n_next_part, 2_int64)
    call load_local(nest%share_first, t_i64)
    call load_local(nest%share_last, t_i64)
    call add_plain(o_greater, t_i64)
    call branch(depth - 1, .true.)
  end subroutine open_parts

  subroutine open_iterations(nest)                   ! of the present share
    type(loop_nest), intent(in) :: nest
    call add(o_local, t_none, 0, nest%at)
    call load_local(nest%share_first, t_i64)
    call add_plain(o_store, t_i64)
    call open_block(o_block)
    call open_block(o_loop)
  end subroutine open_iterations

  subroutine close_shares(nest)
    type(loop_nest), intent(in) :: nest
    call close_iterations(nest)
    call close_parts(nest)
  end subroutine close_shares

  subroutine close_iterations(nest)
    type(loop_nest), intent(in) :: nest
    call change_local(nest%at, t_i64, o_add, 1_int64)
    call load_local(nest%at, t_i64)
    call load_local(nest%share_last, t_i64)
    call add_plain(o_less_equal, t_i64)
    call branch(depth, .true.)
    call close_block()
    call close_block()
  end subroutine close_iterations

  subroutine close_parts(nest)
    type(loop_nest), intent(in) :: nest
    call load_local(nest%share_last, t_i64)
    call add_number(o_add, t_i64, 1_int64)
    call load_local(nest%total, t_i64)
    call add_plain(o_equal, t_i64)
    call open_block(o_if)
    call set_local(nest%is_last, t_i32, 1_int64)
    call close_block()
    call branch(depth, .false.)
    call close_block()
    call close_block()
  end subroutine close_parts

  subroutine set_variable(nest, k, round)            ! of the loop k. round: place of the number of its round
    type(loop_nest), intent(in) :: nest
    integer, intent(in) :: k
    integer(int64), intent(in) :: round
    integer :: s, type
    s = nest%variable(k)
    type = ir_type(symbol(s)%type)
    call write_home(s)
    call load_local(nest%first(k), t_i64)
    call load_local(round, t_i64)
    call load_local(nest%step(k), t_i64)
    call add_plain(o_multiply, t_i64)
    call add_plain(o_add, t_i64)
    call convert(t_i64, type)
    call add_plain(o_store, type)
  end subroutine set_variable

  subroutine set_loop_variables(nest)                ! for the iteration nest%at
    type(loop_nest), intent(in) :: nest
    integer(int64) :: rest, round
    integer :: k
    if (nest%count == 1) then
      call set_variable(nest, 1, nest%at)
      return
    end if
    call open_address(rest)
    call load_local(nest%at, t_i64)
    call add_plain(o_store, t_i64)
    do k = nest%count, 1, -1
      call open_address(round)
      call load_local(rest, t_i64)
      call load_local(rest, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_plain(o_divide, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_subtract, t_i64)
      call add_plain(o_store, t_i64)
      call set_variable(nest, k, round)
      call add(o_local, t_none, 0, rest)
      call load_local(rest, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_plain(o_divide, t_i64)
      call add_plain(o_store, t_i64)
    end do
  end subroutine set_loop_variables

  subroutine set_last_variables(nest)                ! as behind the loops, for lastprivate
    type(loop_nest), intent(in) :: nest
    integer :: k
    do k = 1, nest%count
      call set_variable(nest, k, nest%rounds(k))
    end do
  end subroutine set_last_variables

  ! The number of the iteration that depend (sink: ...) means, -1 if there is none. i64
  subroutine write_iteration_of(c, nest)
    integer, intent(in) :: c
    type(loop_nest), intent(in) :: nest
    integer(int64) :: number, round, is_there
    integer :: k, e
    if (node(c)%rank == 3) then
      call load_local(nest%at, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      return
    end if
    call reserve_local(8_int64, 8, number)
    call reserve_local(8_int64, 8, round)
    call reserve_local(8_int64, 8, is_there)
    call set_local(number, t_i64, 0_int64)
    call set_local(is_there, t_i32, 1_int64)
    e = node(c)%child
    do k = 1, nest%count
      if (e == 0) exit
      call add(o_local, t_none, 0, round)
      call write_as(e, t_i64)
      call load_local(nest%first(k), t_i64)
      call add_plain(o_subtract, t_i64)
      call load_local(nest%step(k), t_i64)
      call add_plain(o_divide, t_i64)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, is_there)
      call load_local(is_there, t_i32)
      call write_as(e, t_i64)                        ! a value before the first one gives round 0 with a step > 1
      call load_local(nest%first(k), t_i64)
      call add_plain(o_subtract, t_i64)
      call load_local(nest%step(k), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_number(o_greater_equal, t_i64, 0_int64)
      call add_plain(o_and, t_i32)
      call load_local(round, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_plain(o_less, t_i64)
      call add_plain(o_and, t_i32)
      call add_plain(o_store, t_i32)
      call add(o_local, t_none, 0, number)
      call load_local(number, t_i64)
      call load_local(nest%rounds(k), t_i64)
      call add_plain(o_multiply, t_i64)
      call load_local(round, t_i64)
      call add_plain(o_add, t_i64)
      call add_plain(o_store, t_i64)
      e = node(e)%next
    end do
    call load_local(is_there, t_i32)
    call add_plain(o_if, t_i64)
    call load_local(number, t_i64)
    call add_plain(o_else, t_none)
    call add(o_constant, t_i64, 0, -1_int64)
    call add_plain(o_end, t_none)
  end subroutine write_iteration_of

end module directive_output
