!> Intrinsic assignment to an object with components whose types have a defined assignment of their own (10.2.1.3): it is
!> used for them. There is one procedure for each such type.
module assigned_parts
  use, intrinsic :: iso_fortran_env, only: int64
  use tree, only: node, new_node, e_name, e_member, e_call
  use symbols, only: symbol, types, enter_at, scope, entry, t_integer, b_derived, s_variable, s_generic, s_component, &
                     get_type
  use references, only: find_component, choose_specific, n_assignment
  use ir, only: t_none, t_i64, t_u64, o_add, o_call, o_constant, o_copy_memory, o_clear_memory, o_store, o_load, o_parameter, &
                o_return, o_if, o_not_equal, o_local
  use ir_writer, only: add, add_plain, open_procedure, close_procedure, load_local, reserve_local, set_local, change_local, &
                       open_counted_loop, close_counted_loop, open_block, close_block, add_number
  use fortran_layout, only: bytes_of, needs_free, has_allocatable, has_assigned_part, variable_bytes, has_final, final_of, &
                            has_start, without_final, d_address, d_length
  use fortran_values, only: open_address, add_offset, free_box, free_array, request_type, r_free, r_assign, r_assign_new, &
               write_call_of, &
                            make_constant_box, statement_record, open_statement, close_statement, &
                            load_box_field, write_box_count, write_new_object, interface_or, widen_box, narrow_box
  use defined_transfer, only: name_object_at_symbol
  implicit none
  private
  public :: open_assigned_parts, write_assign

  integer :: v_to, v_from, call_node, to_node, from_node

contains

  subroutine open_assigned_parts()                   ! before the symbols get their places
    integer :: head
    call enter_at(1, 0, s_variable, 0, v_to)
    call enter_at(1, 0, s_variable, 0, v_from)
    symbol(v_to)%type = t_integer
    symbol(v_from)%type = t_integer
    call new_node(e_call, 1, call_node)
    call new_node(e_member, 1, head)
    call new_node(e_name, 1, to_node)
    call new_node(e_name, 1, from_node)
    node(to_node)%symbol = v_to
    node(from_node)%symbol = v_from
    node(head)%child = to_node
    node(head)%last = to_node
    node(head)%next = from_node
    node(call_node)%child = head
    node(call_node)%last = from_node
  end subroutine open_assigned_parts

  subroutine find_assignment(type, rank, s)          ! of the type to itself, 0: none
    integer, intent(in) :: type, rank
    integer, intent(out) :: s
    integer :: generic
    s = 0
    if (types(type)%base /= b_derived) return
    generic = find_component(types(type)%symbol, n_assignment)
    if (generic == 0) return
    if (symbol(generic)%kind /= s_generic) return
    symbol(v_to)%type = type
    symbol(v_from)%type = type
    node(to_node)%type = type
    node(from_node)%type = type
    call choose_specific(generic, call_node, to_node, types(type)%symbol, s)
    if (s == 0) return
    if (symbol(s)%is_deferred) then                  ! of an abstract parent
      s = 0
    else if (rank > 0 .and. .not. symbol(interface_or(s))%is_elemental) then
      s = 0
    end if
  end subroutine find_assignment

  ! Parameters: the new value, which is a copy that nobody needs behind this, and the object
  subroutine write_assign(type, name, with_end)      ! with_end: the object had a value
    integer, intent(in) :: type, name
    logical, intent(in) :: with_end
    integer(int64) :: from, to
    integer :: e, s, final
    call open_procedure(name)
    call open_address(from)
    call add(o_parameter, t_none, 0, 0_int64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(to)
    call add(o_parameter, t_none, 0, 1_int64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    final = 0
    if (with_end) final = final_of(type, 0)
    if (final > 0) then
      call load_local(to, t_u64)
      call add(o_call, t_none, int(symbol(final)%place), 1_int64)
    end if
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e > 0)
      s = entry(e)%symbol
      e = entry(e)%next
      if (symbol(s)%kind == s_component .and. .not. symbol(s)%is_fixed) call assign_part(s, from, to, with_end)
    end do
    call add_plain(o_return, t_none)
    call close_procedure()
  end subroutine write_assign

  subroutine assign_part(s, from, to, with_end)
    integer, intent(in) :: s
    logical, intent(in) :: with_end
    integer(int64), intent(in) :: from, to
    integer(int64) :: source, target, rest, bytes, box
    integer :: name, procedure
    logical :: is_plain
    call open_address(source)
    call load_local(from, t_u64)
    call add_offset(symbol(s)%place)
    call add_plain(o_store, t_u64)
    call open_address(target)
    call load_local(to, t_u64)
    call add_offset(symbol(s)%place)
    call add_plain(o_store, t_u64)
    is_plain = symbol(s)%is_pointer .or. symbol(s)%is_procedure .or. symbol(s)%is_allocatable
    if (symbol(s)%is_allocatable) then
      box = target
      call widen_box(s, box)
      call free_box(box, symbol(s)%type, symbol(s)%rank)
      call narrow_box(s, box)
    end if
    procedure = 0
    if (.not. is_plain) call find_assignment(symbol(s)%type, symbol(s)%rank, procedure)
    if (procedure == 0 .and. .not. is_plain) is_plain = .not. has_assigned_part(symbol(s)%type)
    if (is_plain) then
      call move_part(s, source, target, with_end)
      if (.not. symbol(s)%is_allocatable) return
      call widen_box(s, target)
      call assign_elements(s, target)
      return
    end if
    bytes = bytes_of(symbol(s)%type)
    call reserve_local(8_int64, 8, rest)
    call set_local(rest, t_i64, symbol(s)%elements)
    call open_counted_loop(rest)
    if (procedure > 0) then
      if (with_end .and. has_final(symbol(s)%type)) then
        call request_type(r_free, symbol(s)%type, name)
        call load_local(target, t_u64)
        call add(o_call, t_none, name, 1_int64)
      end if
      call call_assignment(procedure, symbol(s)%type, source, target)
    else
      call load_local(target, t_u64)
      call load_local(source, t_u64)
      if (with_end) call request_type(r_assign, symbol(s)%type, name)
      if (.not. with_end) call request_type(r_assign_new, symbol(s)%type, name)
      call add(o_call, t_none, name, 2_int64)
    end if
    call change_local(source, t_u64, o_add, bytes)
    call change_local(target, t_u64, o_add, bytes)
    call close_counted_loop(rest)
  end subroutine assign_part

  subroutine call_assignment(procedure, type, source, target)
    integer, intent(in) :: procedure, type
    integer(int64), intent(in) :: source, target
    type(statement_record) :: statement
    call open_statement(statement)
    call name_object_at_symbol(v_to, target, type)
    call name_object_at_symbol(v_from, source, type)
    node(node(call_node)%child)%symbol = procedure
    call write_call_of(call_node, procedure, node(call_node)%child, from_node, -1_int64)
    call close_statement(statement)
  end subroutine call_assignment

  ! The new memory of an allocatable component has the values already. Each element gets them once more by the assignments of
  ! its declared type
  subroutine assign_elements(s, box)
    integer, intent(in) :: s
    integer(int64), intent(in) :: box
    integer(int64) :: rest, cursor, from, value
    integer :: type, procedure, name
    if (types(symbol(s)%type)%base /= b_derived) return
    call get_type(b_derived, 0, 0, types(symbol(s)%type)%symbol, type)
    call find_assignment(type, symbol(s)%rank, procedure)
    if (procedure == 0 .and. .not. has_assigned_part(type)) return
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call open_address(rest)
    call write_box_count(box, symbol(s)%rank)
    call add_plain(o_store, t_i64)
    call open_address(cursor)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call reserve_local(bytes_of(type), 16, value)
    call open_address(from)
    call add(o_local, t_none, 0, value)
    call add_plain(o_store, t_u64)
    call open_counted_loop(rest)
    call add(o_local, t_none, 0, value)
    call load_local(cursor, t_u64)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call add_plain(o_copy_memory, t_none)
    if (has_start(type)) then
      call write_new_object(type, cursor, -1)
    else
      call load_local(cursor, t_u64)
      call add(o_constant, t_u64, 0, bytes_of(type))
      call add_plain(o_clear_memory, t_none)
    end if
    if (procedure > 0) then
      call call_assignment(procedure, type, from, cursor)
      if (has_allocatable(type)) then                ! the copy ends
        without_final = .true.
        call request_type(r_free, type, name)
        without_final = .false.
        call load_local(from, t_u64)
        call add(o_call, t_none, name, 1_int64)
      end if
    else
      call request_type(r_assign_new, type, name)
      call load_local(cursor, t_u64)
      call load_local(from, t_u64)
      call add(o_call, t_none, name, 2_int64)
    end if
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(box, t_u64)
    call load_box_field(d_length, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
    call close_counted_loop(rest)
    call close_block()
  end subroutine assign_elements

  subroutine move_part(s, source, target, with_end)           ! what it has belongs to the target afterwards
    integer, intent(in) :: s
    integer(int64), intent(in) :: source, target
    logical, intent(in) :: with_end
    integer(int64) :: bytes, box
    integer :: name
    bytes = variable_bytes(s)
    if (.not. symbol(s)%is_pointer .and. .not. symbol(s)%is_procedure .and. .not. symbol(s)%is_allocatable) then
      if (needs_free(symbol(s)%type) .and. with_end) then
        if (symbol(s)%rank > 0) then
          call make_constant_box(s, target, box)
          call free_array(box, symbol(s)%type)
        else
          call request_type(r_free, symbol(s)%type, name)
          call load_local(target, t_u64)
          call add(o_call, t_none, name, 1_int64)
        end if
      end if
    end if
    call load_local(target, t_u64)
    call load_local(source, t_u64)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_copy_memory, t_none)
    if (.not. symbol(s)%is_allocatable .and. .not. has_allocatable(symbol(s)%type)) return
    call load_local(source, t_u64)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_clear_memory, t_none)
  end subroutine move_part

end module assigned_parts
