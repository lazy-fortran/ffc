!> Input and output of derived types by procedures of the program, declared as read(formatted), write(unformatted) and so on.
!> Such a call has variables that no program names: the unit, iotype, v_list, iostat and iomsg, and the object itself.
!> There is one symbol for each of them. The procedure with the statement gives it a place in its own local memory.
module defined_transfer
  use, intrinsic :: iso_fortran_env, only: int64
  use tree, only: node, new_node, e_name, e_member, e_call
  use symbols, only: symbol, types, enter_at, get_type, find_outward, scope, t_integer, b_character, s_variable, &
                     s_generic, a_assumed, l_assumed
  use references, only: find_component, choose_specific
  use fortran_layout, only: object, h_indirect, h_local, box_bytes, d_address, d_length
  use fortran_values, only: this_unit, open_address, write_box, write_reference, write_call_of, store_scalar_box, &
                            store_kind_of_box
  use ir, only: t_none, t_i32, t_i64, t_u64, o_local, o_constant, o_store, o_call, o_if
  use ir_writer, only: add, add_plain, open_block, close_block, reserve_local, load_local, set_local
  implicit none
  private
  public :: open_defined_transfer, find_defined_transfer, name_defined_object, name_object_at, write_defined_call, &
            name_object_at_symbol

  integer, parameter :: message_length = 256
  integer :: v_object, v_unit, v_kind, v_values, v_status, v_message
  integer :: object_node                             ! in the call that is written
  integer :: call_node(4)                            ! formatted, unformatted, of a procedure of the type, of another one

contains

  subroutine make_variable(type, rank, s)
    integer, intent(in) :: type, rank
    integer, intent(out) :: s
    call enter_at(1, 0, s_variable, 0, s)
    symbol(s)%type = type
    symbol(s)%rank = rank
    if (rank > 0) symbol(s)%shape = a_assumed
  end subroutine make_variable

  subroutine add_name(s, parent, n)                  ! as the last part of another node, 0: of none
    integer, intent(in) :: s, parent
    integer, intent(out) :: n
    integer :: last
    call new_node(e_name, 1, n)
    node(n)%symbol = s
    node(n)%type = symbol(s)%type
    node(n)%rank = symbol(s)%rank
    if (parent == 0) return
    last = node(parent)%last
    if (last > 0) node(last)%next = n
    if (last == 0) node(parent)%child = n
    node(parent)%last = n
  end subroutine add_name

  subroutine open_defined_transfer()                 ! before the symbols get their places
    integer :: t, i, k, n, part, name
    call make_variable(t_integer, 0, v_object)
    call make_variable(t_integer, 0, v_unit)
    call get_type(b_character, 1, l_assumed, 0, t)
    call make_variable(t, 0, v_kind)
    call make_variable(t_integer, 1, v_values)
    call make_variable(t_integer, 0, v_status)
    call get_type(b_character, 1, message_length, 0, t)
    call make_variable(t, 0, v_message)
    do i = 1, 2
      do k = 1, 2
        call new_node(e_call, 1, n)
        call_node(i + 2 * k - 2) = n
        if (k == 1) then
          call new_node(e_member, 1, part)
          node(n)%child = part
          node(n)%last = part
          call add_name(v_object, part, name)
        else
          call add_name(v_object, n, part)           ! stands for the name of the procedure
          call add_name(v_object, n, part)
        end if
        call add_name(v_unit, n, part)
        if (i == 1) then
          call add_name(v_kind, n, part)
          call add_name(v_values, n, part)
        end if
        call add_name(v_status, n, part)
        call add_name(v_message, n, part)
      end do
    end do
  end subroutine open_defined_transfer

  function object_of(k, i) result(n)                 ! its node in such a call
    integer, intent(in) :: k, i
    integer :: n
    n = node(call_node(i + 2 * k - 2))%child
    if (k == 1) n = node(n)%child
    if (k == 2) n = node(n)%next
  end function object_of

  subroutine set_object_type(type, k, i)
    integer, intent(in) :: type, k, i
    symbol(v_object)%type = type
    object_node = object_of(k, i)
    node(object_node)%type = type
  end subroutine set_object_type

  !> The procedure s for this type and the call of it, s = 0: none
  subroutine find_defined_transfer(name, type, is_formatted, s, c)
    integer, intent(in) :: name, type                ! name: such as write(formatted)
    logical, intent(in) :: is_formatted
    integer, intent(out) :: s, c
    integer :: generic, k, i
    i = 2
    if (is_formatted) i = 1
    s = 0
    c = 0
    do k = 1, 2
      if (k == 1) generic = find_component(types(type)%symbol, name)
      if (k == 2) generic = find_outward(this_unit, name)
      if (generic == 0) cycle
      if (symbol(generic)%kind /= s_generic) cycle
      c = call_node(i + 2 * k - 2)
      call set_object_type(type, k, i)
      if (k == 1) call choose_specific(generic, c, object_node, types(type)%symbol, s)
      if (k == 2) call choose_specific(generic, c, 0, 0, s)
      if (s > 0) return
    end do
  end subroutine find_defined_transfer

  subroutine name_object_at_symbol(s, place, type)            ! place: of the address of an object in local memory
    integer(int64), intent(in) :: place
    integer, intent(in) :: s, type
    object(s)%unit = this_unit
    object(s)%home = h_indirect
    object(s)%place = place
    object(s)%length = -1
    object(s)%lower = -1
    object(s)%is_box = types(type)%is_class
  end subroutine name_object_at_symbol

  subroutine name_object_at(place, type)
    integer(int64), intent(in) :: place
    integer, intent(in) :: type
    call name_object_at_symbol(v_object, place, type)
  end subroutine name_object_at

  recursive subroutine name_defined_object(n)        ! the value of a node, or the present element of an array
    integer, intent(in) :: n
    integer(int64) :: place, box
    call open_address(place)
    if (.not. types(node(n)%type)%is_class) then
      call write_reference(n)
    else if (node(n)%rank == 0) then
      call write_box(n, .true.)
    else
      call reserve_local(box_bytes(0, .true.), 8, box)
      call store_scalar_box(n, box, .true.)
      call add(o_local, t_none, 0, box)
    end if
    call add_plain(o_store, t_u64)
    call name_object_at(place, node(n)%type)
  end subroutine name_defined_object

  subroutine place_variable(s, bytes, place)
    integer, intent(in) :: s
    integer(int64), intent(in) :: bytes
    integer(int64), intent(out) :: place
    call reserve_local(bytes, 8, place)
    object(s)%unit = this_unit
    object(s)%home = h_local
    object(s)%place = place
    object(s)%length = -1
    object(s)%lower = -1
  end subroutine place_variable

  !> open_name, close_name: procedures of the library that begin and end the call
  recursive subroutine write_defined_call(c, s, type, open_name, close_name)
    integer, intent(in) :: c, s, type, open_name, close_name
    integer(int64) :: unit, kind, values, status, message
    integer :: head, k, i
    do i = 1, 2
      do k = 1, 2
        if (call_node(i + 2 * k - 2) == c) call set_object_type(type, k, i)
      end do
    end do
    call place_variable(v_unit, 8_int64, unit)
    call place_variable(v_kind, 16_int64, kind)      ! the address and the length
    object(v_kind)%home = h_indirect
    object(v_kind)%length = kind + 8
    call place_variable(v_values, box_bytes(1, .false.), values)
    object(v_values)%is_box = .true.
    call place_variable(v_status, 8_int64, status)
    call place_variable(v_message, int(message_length, int64), message)
    call write_message(message)
    call add(o_local, t_none, 0, values)
    call add(o_local, t_none, 0, kind)
    call add(o_local, t_none, 0, unit)
    call add(o_call, t_i32, open_name, 5_int64)
    call open_block(o_if)
    call set_local(status, t_i32, 0_int64)
    head = 0
    i = node(c)%child
    if (node(i)%kind == e_member) then
      head = i
      node(head)%symbol = s
    end if
    i = node(i)%next
    call write_call_of(c, s, head, i, -1_int64)
    call write_message(message)
    call load_local(status, t_i32)
    call add(o_call, t_none, close_name, 3_int64)
    call close_block()
  end subroutine write_defined_call

  subroutine write_message(place)                    ! as an argument
    integer(int64), intent(in) :: place
    call add(o_local, t_none, 0, place)
    call add(o_constant, t_i32, 0, int(message_length, int64))
  end subroutine write_message

end module defined_transfer
