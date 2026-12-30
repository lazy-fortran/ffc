! What the output needs for types: tables for class, procedures that copy a value or free its memory, initial values. And adapters, through
! which a procedure is called by somebody who only knows its interface. Only those that were requested are written.
module fortran_types
  use, intrinsic :: iso_fortran_env, only: int64
  use messages, only: reject
  use symbols, only: symbol, types, scope, entry, b_derived, b_any, s_component
  use references, only: find_replacement, interface_of
  use ir, only: t_i8
  use ir, only: t_none, t_i64, t_u64, o_data, o_end_data, o_constant, o_address, o_procedure_address, o_parameter, &
                o_load, o_store, o_add, o_multiply, o_not_equal, o_call, o_return, o_if, o_copy_memory, add_operation, t_i32, &
                    o_local, o_or, o_equal
  use ir_writer, only: add, add_plain, add_number, open_procedure, close_procedure, reserve_local, load_local, &
                       change_local, set_local, open_block, close_block, open_counted_loop, close_counted_loop
  use data_image, only: constants, open_image, write_image
  use fortran_layout, only: bytes_of, ir_type, has_allocatable, needs_free, final_of, has_start, needs_start_code, &
               put_components_image, passing_of, takes_addresses, name_of_text, &
                            result_form, parameter_count, is_internal, wanted, wanted_name, wanted_count, d_address, &
                                d_length, d_rank, box_bytes, dimension_place, f_value
  use fortran_values, only: request, requests, r_table, r_copy, r_free, r_template, r_adapter, r_entry, r_free_parts, r_start, &
               copy_local, r_assign, r_assign_new, r_free_array, r_free_own, free_array, call_final_of, store_kind_of_box, &
                   n_count, &
                   n_element, n_narrow, &
               make_constant_box, add_request, request_type, &
               count_bindings, &
                            is_new_binding, binding_number, open_address, load_box_field, add_offset, free_box, &
                            copy_class, begin_unit, n_allocate, n_start, n_finish, write_box_count
  use fortran_objects, only: write_start_code
  use assigned_parts, only: write_assign
  use assembly_calls, only: note_call
  implicit none
  private
  public :: write_requests

contains

  subroutine write_requests()                        ! writing one can bring others
    integer :: i
    i = 0
    do
      do while (wanted_count > 0)
        call add_request(r_adapter, wanted(wanted_count), wanted_name(wanted_count))
        wanted_count = wanted_count - 1
      end do
      if (i == requests) exit
      i = i + 1
      call begin_unit(0)
      select case (request(i)%kind)
      case (r_table)
        call write_type_table(request(i)%subject, request(i)%name)
      case (r_copy)
        call write_copy(request(i)%subject, request(i)%name)
      case (r_free)
        call write_free(request(i)%subject, request(i)%name, .true., .true.)
      case (r_free_parts)
        call write_free(request(i)%subject, request(i)%name, .false., .true.)
      case (r_free_array)
        call write_free_array(request(i)%subject, request(i)%name)
      case (r_free_own)
        call write_free(request(i)%subject, request(i)%name, .false., .false.)
      case (r_template)
        call write_template(request(i)%subject, request(i)%name)
      case (r_start)
        call write_start_code(request(i)%subject, request(i)%name)
      case (r_assign)
        call write_assign(request(i)%subject, request(i)%name, .true.)
      case (r_assign_new)
        call write_assign(request(i)%subject, request(i)%name, .false.)
      case default
        call write_adapter(request(i)%subject, request(i)%name)
      end select
    end do
  end subroutine write_requests

  ! ------ Tables

  subroutine write_type_table(type, name)
    integer, intent(in) :: type, name
    integer :: s, parent, count, i, copy, free, template, start, free_all, binding
    s = types(type)%symbol
    parent = 0
    count = 0
    copy = 0
    free = 0
    template = 0
    start = 0
    free_all = 0
    if (types(type)%base == b_derived) then
      if (symbol(s)%parent > 0) call request_type(r_table, symbol(symbol(s)%parent)%type, parent)
      count = count_bindings(s)
      if (has_allocatable(type)) call request_type(r_copy, type, copy)
      if (needs_free(type)) call request_type(r_free, type, free)
      if (needs_free(type)) call request_type(r_free_array, type, free_all)
      if (has_start(type)) call request_type(r_template, type, template)
      if (needs_start_code(type)) call request_type(r_start, type, start)
    end if
    call add_operation(constants, o_data, t_none, name, 8_int64)
    call add_operation(constants, o_constant, t_i64, 0, bytes_of(type))
    call put_address(o_address, parent)
    call put_address(o_procedure_address, copy)
    call put_address(o_procedure_address, free)
    call put_address(o_address, template)
    call put_address(o_procedure_address, start)
    call put_address(o_procedure_address, free_all)
    do i = 1, count
      call find_binding(s, i, binding)
      call put_address(o_procedure_address, binding)
    end do
    call add_operation(constants, o_end_data, t_none, 0, 0_int64)
  end subroutine write_type_table

  subroutine put_address(operation, name)            ! into data. name = 0: none
    integer, intent(in) :: operation, name
    if (name == 0) call add_operation(constants, o_constant, t_i64, 0, 0_int64)
    if (name > 0) call add_operation(constants, operation, t_none, name, 0_int64)
  end subroutine put_address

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

  subroutine write_template(type, name)              ! a value with the initial values of all components
    integer, intent(in) :: type, name
    logical :: is_complete
    is_complete = .true.                             ! write_start_code does the rest
    call open_image()
    call put_components_image(0, type, is_complete)
    call write_image(name, bytes_of(type), 8)
  end subroutine write_template

  ! ------ Copies. Parameters: the old value, the memory for the new one

  subroutine write_copy(type, name)
    integer, intent(in) :: type, name
    integer(int64) :: from, to
    integer :: e, s
    call open_procedure(name)
    call store_parameter(0, from)
    call store_parameter(1, to)
    call load_local(to, t_u64)
    call load_local(from, t_u64)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call add_plain(o_copy_memory, t_none)
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      s = entry(e)%symbol
      if (is_own_memory(s)) then
        call copy_component(s, from, to)
      else if (is_part_with_memory(s)) then
        call visit_parts(s, from, to)
      end if
      e = entry(e)%next
    end do
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_copy

  subroutine store_parameter(number, place)          ! an address
    integer, intent(in) :: number
    integer(int64), intent(out) :: place
    call open_address(place)
    call add(o_parameter, t_none, 0, int(number, int64))
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine store_parameter

  function is_own_memory(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_component .and. symbol(s)%is_allocatable
  end function is_own_memory

  function is_part_with_memory(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_component .and. .not. symbol(s)%is_pointer .and. .not. symbol(s)%is_procedure
    if (answer) answer = has_allocatable(symbol(s)%type)
  end function is_part_with_memory

  function is_part_to_end(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_component .and. .not. symbol(s)%is_pointer .and. .not. symbol(s)%is_procedure
    if (answer) answer = needs_free(symbol(s)%type)
  end function is_part_to_end

  subroutine open_part(address, s, place)            ! the address of a component into a new local variable
    integer(int64), intent(in) :: address
    integer, intent(in) :: s
    integer(int64), intent(out) :: place
    call open_address(place)
    call load_local(address, t_u64)
    call add_offset(symbol(s)%place)
    call add_plain(o_store, t_u64)
  end subroutine open_part

  subroutine visit_parts(s, from, to)                ! each element of a component. to < 0: free it
    integer, intent(in) :: s
    integer(int64), intent(in) :: from, to
    integer(int64) :: source, target, rest
    integer :: name
    target = -1
    call open_part(from, s, source)
    if (to < 0 .and. symbol(s)%rank > 0) then
      call make_constant_box(s, source, target)
      call free_array(target, symbol(s)%type)
      return
    end if
    if (to >= 0) call open_part(to, s, target)
    call reserve_local(8_int64, 8, rest)
    call set_local(rest, t_i64, symbol(s)%elements)
    if (to < 0) call request_type(r_free, symbol(s)%type, name)
    if (to >= 0) call request_type(r_copy, symbol(s)%type, name)
    call open_counted_loop(rest)
    if (to >= 0) call load_local(target, t_u64)
    call load_local(source, t_u64)
    if (to < 0) call add(o_call, t_none, name, 1_int64)
    if (to >= 0) call add(o_call, t_none, name, 2_int64)
    call change_local(source, t_u64, o_add, bytes_of(symbol(s)%type))
    if (to >= 0) call change_local(target, t_u64, o_add, bytes_of(symbol(s)%type))
    call close_counted_loop(rest)
  end subroutine visit_parts

  subroutine copy_component(s, from, to)             ! allocatable. The box is copied already
    integer, intent(in) :: s
    integer(int64), intent(in) :: from, to
    integer(int64) :: old, new, memory, bytes, table, source, target, rest
    integer :: name, rank
    rank = symbol(s)%rank
    call open_part(from, s, old)
    call open_part(to, s, new)
    call load_local(old, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call open_address(bytes)
    call write_box_count(old, rank)
    call load_local(old, t_u64)
    call load_box_field(d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call add_plain(o_store, t_i64)
    call open_address(memory)
    call load_local(bytes, t_i64)
    call add(o_call, t_i64, n_allocate, 1_int64)
    call add_plain(o_store, t_i64)
    if (types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base == b_any) then
      call open_address(table)
      call load_local(old, t_u64)
      call load_box_field(dimension_place(rank + 1, 0), t_u64)
      call add_plain(o_store, t_u64)
      call copy_class(memory, old, table, rank)
    else if (has_allocatable(symbol(s)%type)) then
      call open_address(source)
      call load_local(old, t_u64)
      call load_box_field(d_address, t_u64)
      call add_plain(o_store, t_u64)
      call open_address(target)
      call load_local(memory, t_u64)
      call add_plain(o_store, t_u64)
      call open_address(rest)
      call write_box_count(old, rank)
      call add_plain(o_store, t_i64)
      call request_type(r_copy, symbol(s)%type, name)
      call open_counted_loop(rest)
      call load_local(target, t_u64)
      call load_local(source, t_u64)
      call add(o_call, t_none, name, 2_int64)
      call change_local(source, t_u64, o_add, bytes_of(symbol(s)%type))
      call change_local(target, t_u64, o_add, bytes_of(symbol(s)%type))
      call close_counted_loop(rest)
    else
      call load_local(memory, t_u64)
      call load_local(old, t_u64)
      call load_box_field(d_address, t_u64)
      call load_local(bytes, t_u64)
      call add_plain(o_copy_memory, t_none)
    end if
    call load_local(new, t_u64)
    call load_local(memory, t_u64)
    call add_plain(o_store, t_u64)
    call close_block()
  end subroutine copy_component

  subroutine write_free(type, name, with_final, with_parent)     ! what the components of a value have
    integer, intent(in) :: type, name
    logical, intent(in) :: with_final, with_parent
    integer(int64) :: from, box, value
    integer :: e, s, parent
    call open_procedure(name)
    call store_parameter(0, from)
    s = 0
    if (with_final) s = final_of(type, 0)
    if (s > 0) then
      if (final_rank(s) == 0) then
        call load_local(from, t_u64)
        call add(o_call, t_none, int(symbol(s)%place), 1_int64)
      else
        call reserve_local(box_bytes(0, .true.), 8, value)
        call copy_local(value + d_address, from, t_u64)
        call set_local(value + d_length, t_i64, bytes_of(type))
        call store_kind_of_box(value, 0, 0)
        call open_address(box)
        call add(o_local, t_none, 0, value)
        call add_plain(o_store, t_u64)
        call call_final_of(s, box)
      end if
    end if
    parent = symbol(types(type)%symbol)%parent
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      s = entry(e)%symbol
      if (parent > 0 .and. symbol(s)%kind == s_component .and. symbol(s)%place == 0 .and. is_of_type(s, parent)) then
      else if (is_own_memory(s)) then
        call open_part(from, s, box)
        call free_box(box, symbol(s)%type, symbol(s)%rank)
      else if (is_part_to_end(s)) then
        call visit_parts(s, from, -1_int64)
      end if
      e = entry(e)%next
    end do
    if (parent > 0 .and. with_parent) then
      if (needs_free(symbol(parent)%type)) then
        call request_type(r_free, symbol(parent)%type, e)
        call load_local(from, t_u64)
        call add(o_call, t_none, e, 1_int64)
      end if
    end if
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_free

  function is_of_type(s, type) result(answer)
    integer, intent(in) :: s, type
    logical :: answer
    answer = .false.
    if (symbol(s)%type > 0) answer = types(symbol(s)%type)%symbol == type
    if (symbol(s)%rank /= 0 .or. symbol(s)%is_allocatable .or. symbol(s)%is_pointer) answer = .false.
  end function is_of_type

  function final_rank(s) result(rank)                ! -1: any
    integer, intent(in) :: s
    integer :: rank
    rank = symbol(entry(scope(symbol(s)%inner)%first)%symbol)%rank
  end function final_rank

  subroutine open_elements(box, rest, number, cursor)            ! cursor: place of the address of each one
    integer(int64), intent(in) :: box
    integer(int64), intent(out) :: rest, number, cursor
    call open_address(rest)
    call load_local(box, t_u64)
    call add(o_call, t_i64, n_count, 1_int64)
    call add_plain(o_store, t_i64)
    call reserve_local(8_int64, 8, number)
    call set_local(number, t_i64, 0_int64)
    call open_counted_loop(rest)
    call open_address(cursor)
    call load_local(number, t_i64)
    call load_local(box, t_u64)
    call add(o_call, t_i64, n_element, 2_int64)
    call add_plain(o_store, t_i64)
  end subroutine open_elements

  subroutine close_elements(rest, number)
    integer(int64), intent(in) :: rest, number
    call change_local(number, t_i64, o_add, 1_int64)
    call close_counted_loop(rest)
  end subroutine close_elements

  ! All elements of an array of any rank, or one object. Parameter: a box. First the procedure for this rank or the one
  ! for a single object, then what the components have, then the part that comes from the type it extends
  subroutine write_free_array(type, name)
    integer, intent(in) :: type, name
    integer(int64) :: box, rank_place, is_done, rest, number, cursor, parts
    integer :: s, single, rank, parent, own
    logical :: is_open
    call open_procedure(name)
    call store_parameter(0, box)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call reserve_local(8_int64, 8, rank_place)
    call add(o_local, t_none, 0, rank_place)
    call load_local(box, t_u64)
    call load_box_field(d_rank, t_i8)
    call add_plain(o_store, t_i32)
    call reserve_local(8_int64, 8, is_done)
    call set_local(is_done, t_i32, 0_int64)
    single = final_of(type, 0)
    if (single > 0) then
      if (final_rank(single) /= 0) single = 0
    end if
    do rank = 1, 15
      s = final_of(type, rank)
      if (s == 0) cycle
      if (final_rank(s) /= rank) cycle
      call load_local(rank_place, t_i32)
      call add_number(o_equal, t_i32, int(rank, int64))
      call open_block(o_if)
      call call_final_of(s, box)
      call set_local(is_done, t_i32, 1_int64)
      call close_block()
    end do
    s = final_of(type, 16)                           ! for any rank
    if (s > 0) then
      call load_local(is_done, t_i32)
      call add_number(o_equal, t_i32, 0_int64)
      call open_block(o_if)
      call call_final_of(s, box)
      call close_block()
    end if
    if (single > 0) then
      call open_elements(box, rest, number, cursor)
      call load_local(is_done, t_i32)
      if (.not. symbol(single)%is_elemental) then
        call load_local(rank_place, t_i32)
        call add_plain(o_or, t_i32)
      end if
      call add_number(o_equal, t_i32, 0_int64)
      call open_block(o_if)
      call load_local(cursor, t_u64)
      call add(o_call, t_none, int(symbol(single)%place), 1_int64)
      call close_block()
      call close_elements(rest, number)
    end if
    call request_type(r_free_own, type, own)
    call open_elements(box, rest, number, cursor)
    call load_local(cursor, t_u64)
    call add(o_call, t_none, own, 1_int64)
    call close_elements(rest, number)
    parent = symbol(types(type)%symbol)%parent
    is_open = parent > 0
    if (is_open) is_open = needs_free(symbol(parent)%type)
    if (is_open) then
      call reserve_local(box_bytes(15, .true.), 8, parts)
      call add(o_constant, t_i64, 0, bytes_of(symbol(parent)%type))
      call add(o_local, t_none, 0, parts)
      call load_local(box, t_u64)
      call add(o_call, t_none, n_narrow, 3_int64)
      call open_address(cursor)
      call add(o_local, t_none, 0, parts)
      call add_plain(o_store, t_u64)
      call free_array(cursor, symbol(parent)%type)
    end if
    call close_block()
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_free_array

  ! ------ Adapters: all arguments are addresses, the last parameter is the local memory of the procedure around

  subroutine write_adapter(s, name)                  ! between a caller and s, where only one of them has values for addresses
    integer, intent(in) :: s, name
    integer :: count, type, form
    call open_procedure(name)
    form = result_form(s)
    count = 0
    if (form > f_value) count = 1
    if (is_internal(s)) call pass(count_parameters(s) + count)
    if (symbol(s)%arguments > 0) &
      call pass_arguments(scope(symbol(s)%inner)%first, 1, symbol(s)%arguments, count, takes_addresses(s))
    if (form > f_value) call pass(0)
    count = count + count_parameters(s)
    if (is_internal(s)) count = count + 1
    type = t_none
    if (form == f_value) type = ir_type(symbol(s)%type)
    call add(o_call, type, int(symbol(s)%place), int(count, int64))
    call add_plain(o_return, type)
    call close_procedure()
  end subroutine write_adapter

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

  function count_parameters(s) result(count)
    integer, intent(in) :: s
    integer :: count, e, i
    count = 0
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      count = count + parameter_count(entry(e)%symbol)
      e = entry(e)%next
    end do
  end function count_parameters

  subroutine pass(number)                            ! a parameter as it is
    integer, intent(in) :: number
    call add(o_parameter, t_none, 0, int(number, int64))
    call add_plain(o_load, t_u64)
  end subroutine pass

  recursive subroutine pass_arguments(e, number, last, place, gives_addresses)      ! the last one first
    integer, intent(in) :: e, number, last, place    ! place: of the first parameter
    logical, intent(in) :: gives_addresses
    integer :: d, i
    logical :: is_changed
    d = entry(e)%symbol
    if (number < last) &
      call pass_arguments(entry(e)%next, number + 1, last, place + parameter_count(d), gives_addresses)
    is_changed = passing_of(d, .true.) == f_value .and. passing_of(d, .false.) /= f_value
    if (is_changed .and. gives_addresses) then
      call add(o_parameter, t_none, 0, int(place, int64))
      return
    end if
    do i = parameter_count(d) - 1, 0, -1
      call pass(place + i)
    end do
    if (is_changed .and. .not. gives_addresses) call add_plain(o_load, ir_type(symbol(d)%type))
  end subroutine pass_arguments

end module fortran_types
