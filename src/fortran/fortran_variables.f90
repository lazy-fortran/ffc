! The memory of arguments and variables: what a procedure or block gives them at its beginning and takes back at its end.
module fortran_variables
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: token, statement
  use messages, only: reject, checks_bounds, rule_bounds, fills_integers, unset_real, unset_logical, unset_text
  use run_time_checks, only: is_checked_for
  use fortran_values, only: check_argument_length, n_fill
  use tree, only: node, e_name
  use symbols, only: symbol, types, scope, entry, s_program, s_variable, intent_in, intent_out, intent_inout, a_assumed, &
                     a_explicit, a_assumed_size
  use array_sizes, only: part
  use rule_numbers, only: r_execution_part, r_entry_stmt, r_implicit_part, r_specification_part
  use ir, only: t_none, t_i32, t_i64, t_u64, o_constant, o_local, o_parameter, o_load, o_store, o_add, o_subtract, &
                o_and, o_or, o_not_equal, o_equal, o_less, o_call, o_call_address, o_if
  use ir_writer, only: add, add_plain, add_number, reserve_local, load_local, set_local, open_block, close_block, &
                       open_counted_loop, close_counted_loop
  use c_calls, only: given
  use fortran_layout, only: find_unset
  use fortran_layout, only: is_value_type, is_wide, ir_type, &
                          has_allocatable, has_final, without_final, takes_addresses, bytes_of, variable_bytes, passing_of, &
                          needs_free, has_start, has_given_start, &
                          storage, group, group_limit, box_bytes, dimension_place, is_text, &
                          closure_bytes, d_address, d_length, object, h_none, h_local, h_parameter, h_indirect, &
                          f_value, f_box, f_text, f_raw, f_raw_text, f_closure
  use fortran_values, only: statement_record, open_statement, close_statement, this_unit, write_as, &
                          write_home, widen_box, narrow_box, write_presence, free_box, free_array, &
                          table_free_array, make_constant_box, &
                          write_box_count, open_address, load_box_field, clear, fail_if, convert, store_kind_of_box, &
                          request_type, r_free, r_free_parts, add_box_end, n_element, n_free, open_placement, take_placed
  use fortran_objects, only: write_declared_length, store_declared_bounds, store_length, store_text_bytes, &
                          write_bytes_of_box, renew_components
  use fortran_values, only: expect_taken, needs_no_gaps, n_gather, n_scatter, n_close_up
  use fortran_layout, only: c_name, d_version, has_lower_bound
  use ir, only: o_copy_memory, o_call_address
  use fortran_values, only: table_start, table_template
  use rule_numbers, only: r_directive_private
  use directive_meaning, only: f_copyin, f_copyprivate
  implicit none
  private
  public :: free_privates, start_by_table, start_class, gather_arguments, scatter_arguments
  public :: is_result_of_entry, find_entry_results, load_parameter, open_arguments, open_needed, open_raw_array, &
            open_variables, open_new_box, free_variables, open_first_element, group_unit, this_procedure, entry_result, &
            entry_results, is_far, open_variable, write_variable_bytes, open_local, free_variable

  integer :: group_unit(group_limit)                 ! the procedure that has reserved the memory of the group
  integer :: this_procedure                          ! 0: the main program
  integer(int64), parameter :: large = 65536         ! larger local variables are no part of the stack
  integer :: entry_result(100), entry_results = 0
  integer :: copy_of(100), copies = 0                ! arguments without gaps of a procedure with bind(c), their boxes and copies
  integer(int64) :: copy_box(100), copy_address(100)

contains

  function is_result_of_entry(r) result(answer)      ! of the procedure or one of its entries
    integer, intent(in) :: r
    logical :: answer
    integer :: i
    answer = .false.
    do i = 1, entry_results
      if (entry_result(i) == r) answer = .true.
    end do
  end function is_result_of_entry

  recursive subroutine note_entries(part)
    integer, intent(in) :: part
    integer :: child
    child = node(part)%child
    do while (child > 0)
      if (node(child)%kind == r_implicit_part) call note_entries(child)
      if (node(child)%kind == r_entry_stmt) then
        if (entry_results > size(entry_result) - 2) call reject(node(child)%token, 'too many entries')
        entry_results = entry_results + 1
        entry_result(entry_results) = symbol(node(child)%symbol)%result
      end if
      child = node(child)%next
    end do
  end subroutine note_entries

  subroutine find_entry_results(n)
    integer, intent(in) :: n
    integer :: part
    logical :: is_target
    entry_results = 0
    if (symbol(node(n)%symbol)%result == 0) return
    part = node(n)%child
    do while (part > 0)
      if (node(part)%kind == r_specification_part .or. node(part)%kind == r_execution_part) call note_entries(part)
      part = node(part)%next
    end do
    if (entry_results == 0) return
    entry_results = entry_results + 1
    entry_result(entry_results) = symbol(node(n)%symbol)%result
    is_target = .false.
    do part = 1, entry_results
      is_target = is_target .or. symbol(entry_result(part))%is_target
    end do
    do part = 1, entry_results
      symbol(entry_result(part))%is_target = is_target
    end do
  end subroutine find_entry_results

  subroutine load_parameter(number)                  ! an address
    integer(int64), intent(in) :: number
    call add(o_parameter, t_none, 0, number)
    call add_plain(o_load, t_u64)
  end subroutine load_parameter

  subroutine check_given_length(d, way)              ! of a text, with -fcheck=bounds
    integer, intent(in) :: d, way
    integer(int64) :: given, wanted, known
    if (.not. is_text(d) .or. (way /= f_text .and. way /= f_box)) return
    if (types(symbol(d)%type)%length < 0 .and. symbol(d)%length == 0) return
    if (symbol(d)%argument == 0 .or. (object(d)%home /= h_parameter .and. way /= f_text)) return
    if (.not. is_checked_for(symbol(d)%token, rule_bounds)) return
    if (symbol(d)%is_optional) then
      call write_presence(d)
      call open_block(o_if)
    end if
    call open_address(given)
    if (way == f_text) then
      if (object(d)%home == h_parameter) then
        call add(o_parameter, t_none, 0, object(d)%place - 1)
        call add_plain(o_load, t_i32)
      else                                           ! copied for internal procedures
        call load_local(object(d)%length, t_i32)
      end if
      call convert(t_i32, t_i64)
    else
      call add(o_parameter, t_none, 0, object(d)%place)
      call add_plain(o_load, t_u64)
      call load_box_field(d_length, t_i64)
    end if
    call add_plain(o_store, t_i64)
    known = object(d)%length
    object(d)%length = -1                            ! that is the length given
    call open_address(wanted)
    call write_declared_length(d)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    object(d)%length = known
    if (way == f_box) then                           ! null() has no length
      call add(o_parameter, t_none, 0, object(d)%place)
      call add_plain(o_load, t_u64)
      call load_box_field(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call load_local(given, t_i64)
      call add_number(o_not_equal, t_i64, 0_int64)
      call add_plain(o_or, t_i32)
      call open_block(o_if)
    end if
    call check_argument_length(d, given, wanted)
    if (way == f_box) call close_block()
    if (symbol(d)%is_optional) call close_block()
  end subroutine check_given_length

  subroutine check_length(s)                         ! of a text(n) that gets a shorter one, whose neighbours would be changed
    integer, intent(in) :: s
    if (types(symbol(s)%type)%length <= 0) return
    if (object(s)%home == h_parameter) then
      call add(o_parameter, t_none, 0, object(s)%place - 1)
      call add_plain(o_load, t_i32)
    else                                             ! copied for internal procedures
      call load_local(object(s)%length, t_i32)
    end if
    call add_number(o_less, t_i32, bytes_of(symbol(s)%type))
    if (symbol(s)%is_optional) then
      call write_presence(s)
      call add_plain(o_and, t_i32)
    end if
    call fail_if('the text given for an argument is too short')
  end subroutine check_length

  ! A procedure with bind(c) closes the gaps of contiguous arguments itself, since C does not (18.3.6). before: the memory
  ! of the copies ends with the procedure
  subroutine gather_arguments(s, before)
    integer, intent(in) :: s
    type(statement_record), intent(out) :: before
    integer :: e, d, i
    integer(int64) :: new, own
    call open_statement(before)
    copies = 0
    if (c_name(s) == 0 .or. symbol(s)%arguments <= 0) return
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      d = entry(e)%symbol
      e = entry(e)%next
      if (passing_of(d, .false.) /= f_box .or. .not. needs_no_gaps(d)) cycle
      if (copies == size(copy_box)) call reject(symbol(d)%token, 'too many arguments')
      copies = copies + 1
      copy_of(copies) = d
      call open_address(copy_box(copies))
      call write_home(d)
      call add_plain(o_store, t_u64)
      call open_address(own)
      call load_local(copy_box(copies), t_u64)
      call add_plain(o_store, t_u64)
      call reserve_local(box_bytes(15, .true.), 8, new)
      call open_address(copy_address(copies))
      call load_local(own, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
      call expect_taken()
      call add(o_local, t_none, 0, copy_address(copies))
      call load_local(own, t_u64)
      call add(o_call, t_i64, n_gather, 1_int64)
      call add_plain(o_store, t_i64)
      call load_local(copy_address(copies), t_u64)
      call load_local(own, t_u64)
      call load_box_field(d_address, t_u64)
      call add_plain(o_not_equal, t_u64)
      call open_block(o_if)
      call add(o_constant, t_i32, 0, 0_int64)
      call load_local(copy_address(copies), t_u64)
      call add(o_local, t_none, 0, new)
      call load_local(own, t_u64)
      call add(o_call, t_none, n_close_up, 4_int64)
      call copy_box_field(new, own, d_version)
      call add(o_local, t_none, 0, own)
      call add(o_local, t_none, 0, new)
      call add_plain(o_store, t_u64)
      call close_block()
      call close_block()
      object(d)%home = h_indirect
      object(d)%place = own
    end do
  end subroutine gather_arguments

  subroutine scatter_arguments(before)
    type(statement_record), intent(in) :: before
    integer :: i
    do i = 1, copies
      if (symbol(copy_of(i))%intent == intent_in) cycle
      call load_local(copy_box(i), t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
      call load_local(copy_address(i), t_u64)
      call load_local(copy_box(i), t_u64)
      call add(o_call, t_none, n_scatter, 2_int64)
      call close_block()
    end do
    copies = 0
    call close_statement(before)
  end subroutine scatter_arguments

  subroutine open_arguments(s)                       ! bounds of arrays, and new values for intent(out)
    integer, intent(in) :: s
    integer :: e, i
    if (symbol(s)%arguments <= 0) return
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      call open_argument(entry(e)%symbol)
      e = entry(e)%next
    end do
  end subroutine open_arguments

  recursive subroutine open_argument(d)
    integer, intent(in) :: d
    integer :: way
    logical :: has_bounds
    type(statement_record) :: statement
    if (object(d)%is_open) return
    object(d)%is_open = .true.
    call open_needed(d)
    way = passing_of(d, .not. takes_addresses(this_procedure))
    call open_statement(statement)
    if (checks_bounds) call check_given_length(d, way)
    if (way == f_text .and. (checks_bounds .or. symbol(d)%intent == intent_out .or. symbol(d)%intent == intent_inout)) &
      call check_length(d)
    if ((way == f_text .or. way == f_raw_text) .and. symbol(d)%length > 0) then
      if (types(symbol(d)%type)%length < 0) then
        object(d)%length = -1                        ! the text given can be longer than declared
        call store_length(d)
      end if
    end if
    if (way == f_raw .or. way == f_raw_text) call open_raw_array(d)
    if (way == f_box .and. .not. symbol(d)%is_allocatable .and. symbol(d)%length > 0 .and. is_text(d)) then
      if (types(symbol(d)%type)%length < 0) call store_length(d)               ! as declared, whatever the argument has
    end if
    if (way == f_box .and. symbol(d)%rank > 0) then
      if (symbol(d)%shape == a_assumed) call store_lower_bounds(d)
      has_bounds = symbol(d)%shape == a_explicit .or. symbol(d)%shape == a_assumed_size
      if (has_bounds .and. .not. symbol(d)%is_allocatable .and. .not. symbol(d)%is_pointer) call open_class_array(d)
    end if
    if (symbol(d)%intent == intent_out .and. way /= f_value .and. way /= f_closure) call renew_argument(d)
    call close_statement(statement)
  end subroutine open_argument

  recursive subroutine open_needed(s)                ! other variables of the procedure in the bounds and the length of s
    integer, intent(in) :: s
    if (symbol(s)%bounds > 0) call open_names(node(symbol(s)%bounds)%child, symbol(s)%scope)
    if (symbol(s)%length > 0) call open_name((symbol(s)%length), symbol(s)%scope)
  end subroutine open_needed

  recursive subroutine open_names(first, place)
    integer, intent(in) :: first, place
    integer :: n
    n = first
    do while (n > 0)
      call open_name(n, place)
      n = node(n)%next
    end do
  end subroutine open_names

  recursive subroutine open_name(n, place)
    integer, intent(in) :: n, place
    integer :: s
    if (node(n)%kind /= e_name) then
      call open_names((node(n)%child), place)
      return
    end if
    s = node(n)%symbol
    if (s == 0) return
    if (symbol(s)%scope /= place .or. symbol(s)%kind /= s_variable) return
    if (symbol(s)%argument > 0) then
      call open_argument(s)
    else if (is_local(s)) then
      call open_local(s)
    end if
  end subroutine open_name

  subroutine open_raw_array(d)                       ! a box with the declared bounds, unless they are constant
    integer, intent(in) :: d
    integer(int64) :: box
    if (.not. object(d)%is_box) return
    call reserve_local(box_bytes(symbol(d)%rank, .false.), 8, box)
    call add(o_local, t_none, 0, box + d_address)
    object(d)%is_box = .false.
    call write_home(d)
    call add_plain(o_store, t_u64)
    call store_text_bytes(d, box)
    call store_declared_bounds(d, box)
    object(d)%is_box = .true.
    object(d)%home = h_local
    object(d)%place = box
  end subroutine open_raw_array

  subroutine open_class_array(d)                     ! a box with the declared bounds. The elements have no gaps
    integer, intent(in) :: d
    integer(int64) :: box, given
    call reserve_local(box_bytes(symbol(d)%rank, .true.), 8, box)
    call open_address(given)
    call write_home(d)
    call add_plain(o_store, t_u64)
    if (symbol(d)%is_optional) then
      call add(o_local, t_none, 0, box + d_address)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
      call load_local(given, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
    end if
    call copy_box_field(box, given, d_address)
    call copy_box_field(box, given, d_length)
    call store_declared_bounds(d, box)
    call add(o_local, t_none, 0, box + dimension_place(symbol(d)%rank + 1, 0))
    call load_local(given, t_u64)
    call load_local(given, t_u64)
    call add_box_end()
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    if (symbol(d)%is_optional) call close_block()
    object(d)%home = h_local
    object(d)%place = box
  end subroutine open_class_array

  subroutine copy_box_field(box, given, field)       ! given: place of the address of the other box
    integer(int64), intent(in) :: box, given
    integer, intent(in) :: field
    call add(o_local, t_none, 0, box + field)
    call load_local(given, t_u64)
    call load_box_field(field, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine copy_box_field

  subroutine store_lower_bounds(d)                   ! a(0:)
    integer, intent(in) :: d
    integer :: n, k
    integer(int64) :: lower
    logical :: is_needed
    if (symbol(d)%bounds == 0) return
    is_needed = .false.
    n = node(symbol(d)%bounds)%child
    do while (n > 0)
      if (node(n)%kind /= 0) is_needed = is_needed .or. has_lower_bound(n)
      n = node(n)%next
    end do
    if (.not. is_needed) return
    call reserve_local(8_int64*symbol(d)%rank, 8, lower)
    k = 0
    n = node(symbol(d)%bounds)%child
    do while (n > 0)
      if (node(n)%kind /= 0) then
        call add(o_local, t_none, 0, lower + 8*k)
        if (has_lower_bound(n)) call write_as(node(node(n)%child)%child, t_i64)
        if (.not. has_lower_bound(n)) call add(o_constant, t_i64, 0, 1_int64)
        call add_plain(o_store, t_i64)
        k = k + 1
      end if
      n = node(n)%next
    end do
    object(d)%lower = lower
  end subroutine store_lower_bounds

  subroutine renew_argument(d)                       ! intent(out)
    integer, intent(in) :: d
    integer(int64) :: address
    logical :: is_class
    is_class = types(symbol(d)%type)%is_class .and. symbol(d)%rank >= 0
    if (.not. symbol(d)%is_allocatable .and. .not. has_given_start(symbol(d)%type) .and. .not. needs_free(symbol(d)%type) .and. &
        .not. is_class) return
    if (symbol(d)%is_pointer .or. (is_class .and. symbol(d)%shape == a_assumed_size)) return
    if (symbol(d)%is_optional) call write_presence(d)
    if (symbol(d)%is_optional) call open_block(o_if)
    if (symbol(d)%is_allocatable) then
      call open_address(address)
      call write_home(d)
      call add_plain(o_store, t_u64)
      call widen_box(d, address)
      call free_box(address, symbol(d)%type, symbol(d)%rank)
      call narrow_box(d, address)
    else if (is_class) then
      call renew_class(d)
    else
      call renew_components(d)
    end if
    if (symbol(d)%is_optional) call close_block()
  end subroutine renew_argument

  subroutine renew_class(d)                          ! by the type that the object has now
    integer, intent(in) :: d
    integer(int64) :: to, table
    call open_class(d, to, table)
    call load_local(table, t_u64)
    call load_box_field(table_free_array, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(to, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_free_array, t_u64)
    call add(o_call_address, t_none, 0, 1_int64)
    call close_block()
    call start_class(d)
  end subroutine renew_class

  subroutine open_class(d, to, table)                ! places with the address of its box and that of its type
    integer, intent(in) :: d
    integer(int64), intent(out) :: to, table
    call open_address(to)
    call write_home(d)
    call add_plain(o_store, t_u64)
    call open_address(table)
    call load_local(to, t_u64)
    call load_box_field(dimension_place(symbol(d)%rank + 1, 0), t_u64)
    call add_plain(o_store, t_u64)
  end subroutine open_class

  subroutine start_class(d)                          ! first values by the type that the object has now
    integer, intent(in) :: d
    integer(int64) :: to, table, count, cursor
    call open_class(d, to, table)
    call open_address(count)
    call write_box_count(to, symbol(d)%rank)
    call add_plain(o_store, t_i64)
    call reserve_local(8_int64, 8, cursor)
    call open_counted_loop(count)
    call add(o_local, t_none, 0, cursor)
    call load_local(count, t_i64)
    call add_number(o_subtract, t_i64, 1_int64)
    call load_local(to, t_u64)
    call add(o_call, t_i64, n_element, 2_int64)
    call add_plain(o_store, t_u64)
    call start_by_table(cursor, table, to)
    call close_counted_loop(count)
  end subroutine start_class

  function is_local(s) result(answer)                ! declared here and not saved
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_variable .and. symbol(s)%argument == 0 .and. .not. symbol(s)%is_saved
    if (answer) answer = symbol(s)%type > 0 .or. symbol(s)%is_procedure
    if (answer .and. this_procedure > 0) answer = symbol(this_procedure)%result /= s
    if (answer .and. entry_results > 0) answer = .not. is_result_of_entry(s)
  end function is_local

  subroutine open_variables(place)                   ! of a scope
    integer, intent(in) :: place
    integer :: e, s
    e = scope(place)%first
    do while (e /= 0)                                ! the instructions can be written several times: for each entry
      object(entry(e)%symbol)%is_open = object(entry(e)%symbol)%is_open .and. place == this_unit
      e = entry(e)%next
    end do
    e = scope(place)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%scope == place .and. is_local(s)) then
        call open_local(s)
      else if (symbol(s)%scope == place .and. symbol(s)%kind == s_variable .and. symbol(s)%is_saved) then
        if ((symbol(s)%is_allocatable .or. symbol(s)%is_pointer) .and. symbol(s)%length > 0 .and. is_text(s)) &
          call open_saved_text(s)
      end if
      e = entry(e)%next
    end do
  end subroutine open_variables

  subroutine open_saved_text(s)                      ! character(k), save, a pointer or not allocated: k can change
    integer, intent(in) :: s
    call open_needed(s)
    if (symbol(s)%is_allocatable) then
      call write_home(s)
      call load_box_field(d_address, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call open_block(o_if)
    end if
    call write_home(s)
    call add(o_constant, t_u64, 0, int(d_length, int64))
    call add_plain(o_add, t_u64)
    call write_declared_length(s)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    if (symbol(s)%is_allocatable) call close_block()
  end subroutine open_saved_text

  recursive subroutine open_local(s)
    integer, intent(in) :: s
    type(statement_record) :: statement
    if (object(s)%is_open) return
    object(s)%is_open = .true.
    call open_needed(s)
    call open_statement(statement)
    call open_variable(s)
    call close_statement(statement)
  end subroutine open_local

  subroutine open_variable(s)                        ! allocatable arrays are not allocated, components have their initial values
    integer, intent(in) :: s
    integer(int64) :: bytes
    integer :: g
    object(s)%unit = this_unit
    object(s)%home = h_local
    object(s)%length = -1
    if (symbol(s)%is_procedure) then
      call reserve_local(closure_bytes, 8, object(s)%place)
      call clear(object(s)%place, closure_bytes)
      return
    end if
    if (symbol(s)%address > 0) then                  ! pointer (p, a): another variable has the address
      if (.not. object(s)%is_box) return
      call reserve_local(variable_bytes(s), 8, object(s)%place)
      call store_length(s)
      call store_text_bytes(s, object(s)%place)
      call store_declared_bounds(s, object(s)%place)
      return
    end if
    if (storage(s)%group > 0) then                   ! the first one of the group brings the memory for all
      g = storage(s)%group
      if (group_unit(g) /= this_unit) then
        call reserve_local(group(g)%behind - group(g)%first, 8, group(g)%place)
        group_unit(g) = this_unit
      end if
      object(s)%place = group(g)%place + storage(s)%offset
      if (has_start(symbol(s)%type)) call renew_components(s)
      return
    end if
    if (object(s)%is_box) then
      call reserve_local(variable_bytes(s), 8, object(s)%place)
      if (symbol(s)%is_allocatable .or. symbol(s)%is_pointer .or. types(symbol(s)%type)%is_class) then
        call open_new_box(s)
        return
      end if
      call store_length(s)
      call store_text_bytes(s, object(s)%place)
      call store_declared_bounds(s, object(s)%place)
      call add(o_local, t_none, 0, object(s)%place)
      call open_placement(symbol(s)%alignment, symbol(s)%allocator)
      call write_bytes_of_box(object(s)%place, symbol(s)%rank)
      call take_placed(s)
      call add_plain(o_store, t_i64)
    else if (is_far(s)) then
      call store_length(s)
      object(s)%home = h_indirect
      call open_address(object(s)%place)
      call open_placement(symbol(s)%alignment, symbol(s)%allocator)
      call write_variable_bytes(s)
      call take_placed(s)
      call add_plain(o_store, t_i64)
    else
      bytes = variable_bytes(s)
      call reserve_local(bytes, 8, object(s)%place)
      if (is_of_program(s)) call set_to_zero(s, bytes)               ! many programs expect it, as in the data
    end if
    if (has_start(symbol(s)%type)) call renew_components(s)
    if (fills_integers .or. unset_real > 0 .or. unset_logical > 0 .or. unset_text >= 0) call fill_variable(s)
  end subroutine open_variable

  subroutine set_to_zero(s, bytes)
    integer, intent(in) :: s
    integer(int64), intent(in) :: bytes
    if (symbol(s)%rank == 0 .and. is_value_type(symbol(s)%type) .and. .not. is_wide(symbol(s)%type)) then
      call set_local(object(s)%place, ir_type(symbol(s)%type), 0_int64)        ! keeps it in a register
    else
      call clear(object(s)%place, bytes)
    end if
  end subroutine set_to_zero

  function is_of_program(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    integer :: owner
    answer = .false.
    owner = scope(symbol(s)%scope)%owner
    if (owner > 0) answer = symbol(owner)%kind == s_program
  end function is_of_program

  subroutine fill_variable(s)                        ! with the value that the options give for one without a value
    integer, intent(in) :: s
    integer :: unit
    integer(int64) :: low, high
    call find_unset(s, unit, low, high)
    if (unit == 0) return
    call add(o_constant, t_i64, 0, high)             ! the last argument comes first
    call add(o_constant, t_i64, 0, low)
    call add(o_constant, t_i64, 0, int(unit, int64))
    if (object(s)%is_box) then
      call write_bytes_of_box(object(s)%place, symbol(s)%rank)
      call load_local(object(s)%place, t_u64)
    else if (object(s)%home == h_indirect) then
      call write_variable_bytes(s)
      call load_local(object(s)%place, t_u64)
    else
      call add(o_constant, t_i64, 0, variable_bytes(s))
      call add(o_local, t_none, 0, object(s)%place)
    end if
    call add(o_call, t_none, n_fill, 5_int64)
  end subroutine fill_variable

  function is_far(s) result(answer)                  ! its memory is no part of the local memory
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (symbol(s)%is_procedure .or. object(s)%is_box) return
    answer = bytes_of(symbol(s)%type) < 0 .or. variable_bytes(s) > large .or. symbol(s)%alignment > 0 .or. symbol(s)%allocator > 0
  end function is_far

  subroutine write_variable_bytes(s)                 ! i64
    integer, intent(in) :: s
    if (bytes_of(symbol(s)%type) >= 0) then
      call add(o_constant, t_i64, 0, variable_bytes(s))
    else
      call load_local(object(s)%length, t_i32)
      call convert(t_i32, t_i64)
    end if
  end subroutine write_variable_bytes

  subroutine open_new_box(s)                         ! of an allocatable variable or pointer in the local memory
    integer, intent(in) :: s
    integer(int64) :: box
    box = object(s)%place
    call set_local(box + d_address, t_i64, 0_int64)
    if (is_text(s) .and. symbol(s)%length > 0) then
      call store_length(s)
      call store_text_bytes(s, box)
    else
      call set_local(box + d_length, t_i64, max(bytes_of(symbol(s)%type), 0_int64))
    end if
    call store_kind_of_box(box, symbol(s)%rank, (symbol(s)%type))
  end subroutine open_new_box

  subroutine free_privates(n)                        ! the variables a construct has for itself, with their final procedures (OpenMP 5.2, 5.3)
    integer, intent(in) :: n
    integer :: p
    p = node(n)%child
    do while (p > 0)
      if (node(p)%kind == r_directive_private .and. node(p)%type /= f_copyin .and. node(p)%type /= f_copyprivate) &
        call free_variable(symbol(node(p)%symbol)%scope, node(p)%symbol)
      p = node(p)%next
    end do
  end subroutine free_privates

  subroutine free_variables(place)                   ! what the variables of a scope have
    integer, intent(in) :: place
    call free_entries(place, scope(place)%first)
  end subroutine free_variables

  recursive subroutine free_entries(place, e)        ! the last one first
    integer, intent(in) :: place, e
    if (e == 0) return
    call free_entries(place, entry(e)%next)
    call free_variable(place, entry(e)%symbol)
  end subroutine free_entries

  subroutine free_variable(place, s)
    integer, intent(in) :: place, s
    integer(int64) :: address, box
    integer :: name
    if (symbol(s)%argument > 0 .and. symbol(s)%is_value) call free_value(s)
      if (symbol(s)%scope == place .and. is_local(s) .and. object(s)%home /= h_none .and. .not. symbol(s)%is_procedure .and. &
          symbol(s)%address == 0) then
        if (symbol(s)%is_pointer) then
        else if (symbol(s)%is_allocatable) then
          call open_address(address)
          call write_home(s)
          call add_plain(o_store, t_u64)
          call free_box(address, symbol(s)%type, symbol(s)%rank)
        else
          if (needs_free(symbol(s)%type)) then
            if (symbol(s)%rank > 0) then
              call open_address(address)
              call write_home(s)
              call add_plain(o_store, t_u64)
              if (.not. object(s)%is_box) then
                call make_constant_box(s, address, box)
                address = box
              end if
              call free_array(address, symbol(s)%type)
            else
              call request_type(r_free, symbol(s)%type, name)
              call write_home(s)
              call add(o_call, t_none, name, 1_int64)
            end if
          end if
          if (object(s)%is_box) then
            call write_bytes_of_box(object(s)%place, symbol(s)%rank)
            call load_local(object(s)%place, t_u64)
            call add(o_call, t_none, n_free, 2_int64)
          else if (is_far(s)) then
            call write_variable_bytes(s)
            call write_home(s)
            call add(o_call, t_none, n_free, 2_int64)
          end if
        end if
      end if
  end subroutine free_variable

  subroutine free_value(s)                           ! what the components of a dummy argument with value have, without final
    integer, intent(in) :: s
    integer(int64) :: address, box, count, cursor
    integer :: name
    if (.not. has_allocatable(symbol(s)%type) .or. types(symbol(s)%type)%is_class .or. has_final(symbol(s)%type)) return
    call request_type(r_free_parts, symbol(s)%type, name)
    if (symbol(s)%is_optional) call write_presence(s)
    if (symbol(s)%is_optional) call open_block(o_if)
    call open_address(address)
    call write_home(s)
    call add_plain(o_store, t_u64)
    if (symbol(s)%rank == 0) then
      call load_local(address, t_u64)
      call add(o_call, t_none, name, 1_int64)
    else
      if (.not. object(s)%is_box) then
        call make_constant_box(s, address, box)
        address = box
      end if
      call open_address(count)
      call write_box_count(address, symbol(s)%rank)
      call add_plain(o_store, t_i64)
      call open_first_element(address, cursor)
      call open_counted_loop(count)
      call load_local(cursor, t_u64)
      call add(o_call, t_none, name, 1_int64)
      call add(o_local, t_none, 0, cursor)
      call load_local(cursor, t_u64)
      call add(o_constant, t_u64, 0, bytes_of(symbol(s)%type))
      call add_plain(o_add, t_u64)
      call add_plain(o_store, t_u64)
      call close_counted_loop(count)
    end if
    if (symbol(s)%is_optional) call close_block()
  end subroutine free_value

  subroutine open_first_element(to, cursor)
    integer(int64), intent(in) :: to
    integer(int64), intent(out) :: cursor
    call open_address(cursor)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine open_first_element

  subroutine start_by_table(cursor, table, to)       ! the object at the address gets the initial values of its type
    integer(int64), intent(in) :: cursor, table, to
    call load_local(table, t_u64)
    call load_box_field(table_template, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(cursor, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_template, t_u64)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_u64)
    call add_plain(o_copy_memory, t_none)
    call close_block()
    call load_local(table, t_u64)
    call load_box_field(table_start, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(cursor, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_start, t_u64)
    call add(o_call_address, t_none, 0, 1_int64)
    call close_block()
  end subroutine start_by_table

end module fortran_variables
