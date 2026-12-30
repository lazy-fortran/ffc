! The intermediate representation as a WebAssembly module, whose stack of values and blocks it shares.
!
! Integers of up to 32 bits are i32 there, larger ones and addresses i64, with the sizes of memory as on Linux. Memory has 32-bit
! addresses, so an address is shortened where it is made if a load or store follows from it.
!
! Memory of a procedure, upwards from sp of its calls: arguments of its calls, its local memory, its own parameters. Each argument
! takes 8 bytes. All procedures have the same type, no parameters and an i64 as result, so any of them can be called by address.
! A procedure sets sp before each call and finds it anywhere afterwards.
!
! Labels: a part begins at each of them. The smallest block that contains all jumps to its labels becomes a loop around the
! parts, which goes to the part whose number is in the variable state. A jump forward leaves the blocks between and needs no state.
! A block that is entered from outside is dissolved, and its ends become parts too. Jumps into loops need nothing else.
!
! setjmp, here a call of save_place: a part begins behind it, and the procedure receives an exception with the place and the value of
! longjmp, here restore_place. If the place is its own, it goes on at the part that the place names, otherwise it passes the
! exception on. Values that lie on the stack during the call are kept in memory.
!
! Source: WebAssembly Core Specification 2.0, exceptions from 3.0.
module module_output
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to
  use names, only: name_table, enter_text
  use bytes_of_module, only: put, put_number, put_signed, open_part, close_part, set_number, bytes_so_far, write_bytes
  use ir, only: operation, code_list, type_bytes, type_is_signed, type_is_real, t_none, t_i8, t_i16, t_i32, t_u8, t_u16, t_u64, &
                t_f32, t_f64, o_procedure, o_end_procedure, o_data, o_end_data, o_fixed, o_zeros, o_constant, o_address, &
                o_procedure_address, o_local, o_parameter, o_load, o_store, o_assign, o_duplicate, o_discard, o_add, o_subtract, &
                o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, o_equal, &
                o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal, o_convert, o_call, o_call_address, o_return, &
                o_block, o_loop, o_if, o_else, o_end, o_branch, o_branch_if, o_label, o_jump, o_switch, o_case, o_copy_memory, &
                o_square_root, &
                o_clear_memory
  implicit none
  private
  public :: open_module, write_module, close_module

  ! Where a program stands in memory, as the starter of FortOS gives it. The stack ends at the second place
  integer, parameter :: data_start = 65536, stack_end = 16777216, least_stack = 1048576
  integer, parameter :: large = 4096                 ! data without a value, from this size on, only take a place behind the others

  integer, parameter :: i_unreachable = 0, i_block = 2, i_loop = 3, i_if = 4, i_else = 5, i_end = 11, i_branch = 12, &
                        i_branch_if = 13, i_branch_table = 14, i_return = 15, i_call = 16, i_call_address = 17, i_drop = 26, &
                        i_get = 32, i_set = 33, i_tee = 34, i_get_global = 35, i_set_global = 36, i_constant32 = 65, &
                        i_constant64 = 66, i_is_zero32 = 69, i_not_equal64 = 82, i_equal64 = 81, i_less64 = 84, &
                        i_add32 = 106, i_subtract32 = 107, i_multiply32 = 108, i_and32 = 113, i_add64 = 124, i_subtract64 = 125, &
                        i_multiply64 = 126, i_low = 167, i_with_sign = 172, i_without_sign = 173, i_demote = 182, i_promote = 187, &
                        i_bits32 = 188, i_bits64 = 189, i_real32 = 190, i_real64 = 191, i_extend8 = 192, i_extend16 = 193, &
                        i_load64 = 41, i_store64 = 55, i_more = 252, i_throw = 8, i_try = 31
  integer, parameter :: no_value = 64
  ! Classes of values, and their names in a module
  integer, parameter :: c_i32 = 1, c_i64 = 2, c_f32 = 3, c_f64 = 4
  integer, parameter :: class_code(4) = [127, 126, 125, 124]
  ! Variables of each procedure. Global ones: 0 sp, 1 t0
  integer, parameter :: frame = 0, state = 1, target = 2, received = 3, spare(4) = [4, 5, 6, 7]
  ! Procedures from outside: read, write, error, more, stop, and linux if the program calls it
  integer, parameter :: operations = 5
  integer :: imports

  ! ------ The whole module
  integer, allocatable :: function_of(:), place_of(:), table_place(:)    ! of each name, 0: none. The place counts from 1
  integer, allocatable :: empty_place(:)             ! of large empty data, from 1
  integer, allocatable :: in_table(:)                ! names of the procedures whose address is used
  integer, parameter :: first_address = 2            ! 0 is no procedure, and signals use 1 too
  integer :: procedures, table_entries
  integer :: handler                                 ! number of the procedure handle
  integer :: save_name, restore_name                 ! save_place and restore_place
  logical :: has_places                              ! the module uses them
  type(buffer) :: data
  integer :: empty_bytes

  ! A number that is known at the end
  integer, parameter :: p_call = 1, p_address = 2, p_procedure = 3, p_data_address = 4, p_data_procedure = 5
  type :: open_number
    integer :: kind, place, name
    integer(int64) :: n
  end type open_number
  type(open_number), allocatable :: patch(:)
  integer :: patches

  ! ------ The present procedure. A structure is a block, loop, if or the procedure, known by the operation that begins it
  integer, allocatable :: inside(:)                  ! of each operation: the innermost structure
  integer, allocatable :: closing(:)                 ! of a structure: its end
  logical, allocatable :: is_dissolved(:)            ! of a structure
  integer, allocatable :: root(:)                    ! of a structure: the next one that is not dissolved
  integer, allocatable :: parts(:), last_part(:)     ! of a structure: their number, the present one, from 0
  integer, allocatable :: level(:), loop_level(:)    ! of a structure: how deep it and the loop around its parts stand
  integer, allocatable :: part_level(:)              ! and what is directly around the parts
  integer, allocatable :: part(:)                    ! that begins at the operation, or behind the cases of a switch
  integer, allocatable :: depth_at(:)                ! of a structure: values below it
  logical, allocatable :: is_low(:)                  ! the operation makes an address for a load or store
  integer, allocatable :: label_at(:)
  integer :: deep                                    ! open blocks of the module
  integer :: arguments                               ! most of a call
  integer :: saves, kept                             ! calls of save_place, most values below one of them
  integer :: kept_at                                 ! their distance from the frame
  integer :: here                                    ! the innermost structure

  type :: case_table                                 ! neighbouring numbers of a switch. They follow the parts in the table of the root
    integer :: root, switch, first, last, start, length
  end type case_table
  type(case_table), allocatable :: cases(:)
  integer :: tables

  ! Values on the stack
  integer, parameter :: value_limit = 2000
  integer :: value_type(value_limit), value_from(value_limit), depth     ! from: operation that has made it, 0: two values at once

contains

  subroutine open_module(table)
    type(name_table), intent(inout) :: table
    integer, parameter :: room = 4096
    integer :: i
    allocate (function_of(room), place_of(room), table_place(room), empty_place(room), in_table(room), patch(room), cases(room))
    do i = 1, room
      call forget_name(i)
    end do
    procedures = 0
    table_entries = 0
    patches = 0
    empty_bytes = 0
    has_places = .false.
    call open_buffer(data, 65536)
    call enter_text(table, 'save_place', save_name)
    call enter_text(table, 'restore_place', restore_name)
  end subroutine open_module

  subroutine forget_name(i)
    integer, intent(in) :: i
    function_of(i) = 0
    place_of(i) = 0
    table_place(i) = 0
    empty_place(i) = 0
  end subroutine forget_name

  subroutine enlarge(list)
    integer, allocatable, intent(inout) :: list(:)
    integer, allocatable :: larger(:)
    integer :: i
    allocate (larger(2*size(list)))
    do i = 1, size(list)
      larger(i) = list(i)
    end do
    call move_alloc(larger, list)
  end subroutine enlarge

  subroutine need_names(count)
    integer, intent(in) :: count
    integer :: i, old
    do while (size(function_of) < count)
      old = size(function_of)
      call enlarge(function_of)
      call enlarge(place_of)
      call enlarge(table_place)
      call enlarge(empty_place)
      do i = old + 1, 2*old
        call forget_name(i)
      end do
    end do
  end subroutine need_names

  subroutine fail(text)
    character(len=*), intent(in) :: text
    external :: put_error_byte
    integer :: i
    do i = 1, len(text)
      call put_error_byte(ichar(text(i:i)))
    end do
    call put_error_byte(10)
    stop 1
  end subroutine fail

  subroutine add_patch(kind, place, name, n)
    integer, intent(in) :: kind, place, name
    integer(int64), intent(in) :: n
    type(open_number), allocatable :: larger(:)
    integer :: i
    if (patches == size(patch)) then
      allocate (larger(2*patches))
      do i = 1, patches
        larger(i) = patch(i)
      end do
      call move_alloc(larger, patch)
    end if
    patches = patches + 1
    patch(patches)%kind = kind
    patch(patches)%place = place
    patch(patches)%name = name
    patch(patches)%n = n
  end subroutine add_patch

  subroutine put_later(kind, name, n)                ! 5 bytes for the number
    integer, intent(in) :: kind, name
    integer(int64), intent(in) :: n
    integer :: place
    call open_part(place)
    call add_patch(kind, place, name, n)
  end subroutine put_later

  subroutine write_module(list, table)
    type(code_list), intent(in) :: list
    type(name_table), intent(in) :: table
    integer :: i, first
    call need_names(table%count)
    call need_operations(list)
    i = 1
    do while (i <= list%count)
      first = i
      do while (list%op(i)%code /= o_end_data .and. list%op(i)%code /= o_end_procedure)
        i = i + 1
      end do
      if (list%op(first)%code == o_data) call write_data(list, first, i)
      if (list%op(first)%code == o_procedure) call write_procedure(list, first, i)
      i = i + 1
    end do
  end subroutine write_module

  ! ------ Data

  subroutine write_data(list, first, last)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    integer :: i, k, alignment
    alignment = int(list%op(first)%n)
    if (last == first + 2 .and. list%op(first + 1)%code == o_zeros .and. list%op(first + 1)%n >= large) then
      if (list%op(first + 1)%n > stack_end - empty_bytes) call fail('more data than there is room for')
      empty_bytes = alignment*((empty_bytes + alignment - 1)/alignment)
      empty_place(list%op(first)%a) = empty_bytes + 1
      empty_bytes = empty_bytes + int(list%op(first + 1)%n)
      return
    end if
    do while (mod(data%length, alignment) /= 0)
      call put_byte_to(data, 0)
    end do
    place_of(list%op(first)%a) = data%length + 1
    do i = first + 1, last - 1
      select case (list%op(i)%code)
      case (o_fixed)
      case (o_zeros)
        do k = 1, int(list%op(i)%n)
          call put_byte_to(data, 0)
        end do
      case (o_constant)
        call put_bytes_of(list%op(i)%n, type_bytes(list%op(i)%type))
      case default
        k = p_data_address
        if (list%op(i)%code == o_procedure_address) k = p_data_procedure
        call add_patch(k, data%length, list%op(i)%a, list%op(i)%n)
        call put_bytes_of(0_int64, 8)
      end select
    end do
  end subroutine write_data

  subroutine put_bytes_of(n, count)
    integer(int64), intent(in) :: n
    integer, intent(in) :: count
    integer :: i
    do i = 1, count
      call put_byte_to(data, int(iand(ishft(n, 8 - 8*i), 255_int64)))
    end do
  end subroutine put_bytes_of

  ! ------ The structure of a procedure

  subroutine need_operations(list)
    type(code_list), intent(in) :: list
    integer :: i, highest
    if (allocated(inside)) then
      deallocate (inside, closing, is_dissolved, root, parts, last_part, level, loop_level, part_level, part)
      deallocate (depth_at, is_low, label_at)
    end if
    allocate (inside(list%count), closing(list%count), is_dissolved(list%count), root(list%count), parts(list%count))
    allocate (last_part(list%count), level(list%count), loop_level(list%count), part(list%count), depth_at(list%count))
    allocate (is_low(list%count), part_level(list%count))
    highest = 0
    do i = 1, list%count
      closing(i) = 0
      is_dissolved(i) = .false.
      root(i) = 0
      parts(i) = 0
      last_part(i) = 0
      part(i) = 0
      is_low(i) = .false.
      if (list%op(i)%code == o_label) highest = max(highest, list%op(i)%a)
    end do
    allocate (label_at(highest))
    do i = 1, list%count
      if (list%op(i)%code == o_label) label_at(list%op(i)%a) = i
    end do
  end subroutine need_operations

  function is_structure(code) result(r)
    integer, intent(in) :: code
    logical :: r
    r = code == o_block .or. code == o_loop .or. code == o_if
  end function is_structure

  subroutine find_structures(list, first, last)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    integer :: i, s
    here = first
    closing(first) = last
    do i = first, last
      inside(i) = here
      if (is_structure(list%op(i)%code)) here = i
      if (list%op(i)%code == o_end) then
        closing(here) = i
        here = inside(here)
        inside(i) = here
      end if
    end do
    do i = first, last                               ! a jump from outside
      if (list%op(i)%code /= o_jump .and. list%op(i)%code /= o_case) cycle
      s = inside(label_at(list%op(i)%a))
      do while (i < s .or. i > closing(s))
        is_dissolved(s) = .true.
        s = inside(s)
      end do
    end do
    saves = 0
    do i = first, last
      if (list%op(i)%code /= o_call) cycle
      if (list%op(i)%a == save_name .or. list%op(i)%a == restore_name) has_places = .true.
      if (list%op(i)%a /= save_name) cycle
      saves = saves + 1
      s = inside(i)                                  ! the exception can come from anywhere in the procedure
      do while (s /= first)
        if (list%op(s)%type /= t_none) call fail('setjmp in a conditional expression')
        is_dissolved(s) = .true.
        s = inside(s)
      end do
    end do
    do i = first, last                               ! both sides of an if would need their own parts
      if (list%op(i)%code /= o_label) cycle
      s = inside(i)
      do while (is_dissolved(s) .or. list%op(s)%code == o_if)
        if (list%op(s)%type /= t_none) call fail('a label in an expression')
        is_dissolved(s) = .true.
        s = inside(s)
      end do
    end do
    do i = first, last
      if (i > first .and. .not. is_structure(list%op(i)%code)) cycle
      root(i) = i
      if (is_dissolved(i)) root(i) = root(inside(i))
    end do
  end subroutine find_structures

  subroutine add_part(i, s)
    integer, intent(in) :: i, s
    parts(s) = max(parts(s), 1) + 1                  ! the first one begins with the structure
    part(i) = parts(s) - 1
  end subroutine add_part

  subroutine find_parts(list, first, last)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    integer :: i
    here = first
    tables = 0
    do i = first, last
      select case (list%op(i)%code)
      case (o_block, o_loop, o_if)
        here = i
        if (is_dissolved(i) .and. list%op(i)%code == o_loop) call add_part(i, root(i))
      case (o_else)
        if (is_dissolved(here)) call add_part(i, root(here))
      case (o_end)
        if (is_dissolved(here)) call add_part(i, root(here))
        here = inside(here)
      case (o_label)
        call add_part(i, root(here))
      case (o_call)
        if (list%op(i)%a == save_name) call add_part(i, root(here))
      case (o_switch)
        call find_tables(list, i)
      end select
    end do
    do i = 1, tables                                 ! behind the parts
      cases(i)%start = parts(cases(i)%root)
      parts(cases(i)%root) = parts(cases(i)%root) + cases(i)%length
    end do
    do i = 1, tables
      parts(cases(i)%root) = parts(cases(i)%root) - cases(i)%length
    end do
  end subroutine find_parts

  function root_of_case(list, i) result(s)
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    integer :: s
    s = root(inside(label_at(list%op(i)%a)))
  end function root_of_case

  subroutine find_tables(list, i)                    ! from 4 numbers on, of which at least each fourth is there
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    integer, parameter :: longest = 20000
    type(case_table), allocatable :: larger(:)
    integer :: first, last, k
    first = i + 1
    do while (first <= i + list%op(i)%n)
      last = first
      do while (last < i + list%op(i)%n)
        if (root_of_case(list, last + 1) /= root(here)) exit
        if (list%op(last + 1)%n - list%op(last)%n > 8 .or. list%op(last + 1)%n < list%op(last)%n) exit
        if (list%op(last + 1)%n - list%op(first)%n > min(longest, 4*(last - first) + 16)) exit
        last = last + 1
      end do
      if (last >= first + 3 .and. root_of_case(list, first) == root(here)) then
        if (tables == size(cases)) then
          allocate (larger(2*tables))
          do k = 1, tables
            larger(k) = cases(k)
          end do
          call move_alloc(larger, cases)
        end if
        if (part(i) == 0) call add_part(i, root(here))         ! numbers between them go on behind the cases
        tables = tables + 1
        cases(tables)%root = root(here)
        cases(tables)%switch = i
        cases(tables)%first = first
        cases(tables)%last = last
        cases(tables)%start = 0
        cases(tables)%length = int(list%op(last)%n - list%op(first)%n) + 1
      end if
      first = last + 1
    end do
  end subroutine find_tables

  ! ------ Values on the stack

  function class_of(type) result(c)
    integer, intent(in) :: type
    integer :: c
    if (type == t_f32) then
      c = c_f32
    else if (type == t_f64) then
      c = c_f64
    else if (type_bytes(type) == 8) then
      c = c_i64
    else
      c = c_i32
    end if
  end function class_of

  subroutine add_value(type, from)
    integer, intent(in) :: type, from
    if (depth == value_limit) call fail('expression too deep')
    depth = depth + 1
    value_type(depth) = type
    value_from(depth) = from
  end subroutine add_value

  subroutine drop_values(count)
    integer, intent(in) :: count
    depth = depth - count
    if (depth < 0) call fail('an operation without its values')
  end subroutine drop_values

  subroutine use_address(d)
    integer, intent(in) :: d
    if (d < 1) call fail('an operation without its values')
    if (value_from(d) > 0) is_low(value_from(d)) = .true.
  end subroutine use_address

  subroutine follow(list, i)                         ! what the operation does with the stack
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    integer :: code, type
    code = list%op(i)%code
    type = list%op(i)%type
    select case (code)
    case (o_constant)
      call add_value(type, i)
    case (o_address, o_procedure_address, o_local, o_parameter)
      call add_value(t_u64, i)
    case (o_load)
      call use_address(depth)
      call drop_values(1)
      call add_value(type, i)
    case (o_store, o_assign)
      call use_address(depth - 1)
      call drop_values(2)
      if (code == o_assign) call add_value(type, i)
    case (o_duplicate)
      value_from(depth) = 0
      call add_value((value_type(depth)), i)
    case (o_discard, o_branch_if, o_switch)
      call drop_values(1)
    case (o_add, o_subtract, o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right)
      call drop_values(2)
      call add_value(type, i)
    case (o_equal, o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal)
      call drop_values(2)
      call add_value(t_i32, i)
    case (o_negate, o_convert, o_square_root)
      call drop_values(1)
      call add_value(type, i)
    case (o_call, o_call_address)
      if (code == o_call_address) call drop_values(1)
      call drop_values(int(list%op(i)%n))
      if (part(i) > 0) kept = max(kept, depth)
      arguments = max(arguments, int(list%op(i)%n))
      if (type /= t_none) call add_value(type, i)
    case (o_return)
      if (type /= t_none) call drop_values(1)
    case (o_block, o_loop, o_if)
      if (code == o_if) call drop_values(1)
      depth_at(i) = depth
      here = i
    case (o_else)
      depth = depth_at(here)
    case (o_end)
      depth = depth_at(here)
      type = list%op(here)%type
      here = inside(here)
      if (type /= t_none) call add_value(type, i)
    case (o_copy_memory)
      call drop_values(3)
    case (o_clear_memory)
      call drop_values(2)
    end select
  end subroutine follow

  ! ------ Instructions

  subroutine two(instruction, number)
    integer, intent(in) :: instruction, number
    call put(instruction)
    call put_number(number)
  end subroutine two

  subroutine number32(n)
    integer, intent(in) :: n
    call put(i_constant32)
    call put_signed(int(n, int64))
  end subroutine number32

  subroutine number64(n)
    integer(int64), intent(in) :: n
    call put(i_constant64)
    call put_signed(n)
  end subroutine number64

  subroutine constant(type, n)
    integer, intent(in) :: type
    integer(int64), intent(in) :: n
    integer :: i
    select case (class_of(type))
    case (c_i32)
      call put(i_constant32)
      if (n > 2147483647) then
        call put_signed(n - 4294967296_int64)
      else
        call put_signed(n)
      end if
    case (c_i64)
      call number64(n)
    case default
      call put(67 + class_of(type) - c_f32)
      do i = 1, type_bytes(type)
        call put(int(iand(ishft(n, 8 - 8*i), 255_int64)))
      end do
    end select
  end subroutine constant

  subroutine memory(instruction, offset)             ! any address is allowed, a promise of an alignment is not made
    integer, intent(in) :: instruction
    integer(int64), intent(in) :: offset
    call put(instruction)
    call put(0)
    call put_number(int(offset))
  end subroutine memory

  subroutine to_class(type, class)                   ! the value on top
    integer, intent(in) :: type, class
    if (class_of(type) == class) return
    if (type_is_real(type) .or. class > c_i64) call fail('an operation with a value of another type')
    if (class == c_i32) then
      call put(i_low)
    else if (type_is_signed(type)) then
      call put(i_with_sign)
    else
      call put(i_without_sign)
    end if
  end subroutine to_class

  subroutine two_of_class(class)
    integer, intent(in) :: class
    call to_class((value_type(depth)), class)
    if (class_of(value_type(depth - 1)) == class) return
    call two(i_set, spare(class))
    call to_class((value_type(depth - 1)), class)
    call two(i_get, spare(class))
  end subroutine two_of_class

  subroutine wrap(type)                              ! the bits above a small type
    integer, intent(in) :: type
    select case (type)
    case (t_i8)
      call put(i_extend8)
    case (t_i16)
      call put(i_extend16)
    case (t_u8)
      call number32(255)
      call put(i_and32)
    case (t_u16)
      call number32(65535)
      call put(i_and32)
    end select
  end subroutine wrap

  subroutine truth()                                 ! the value on top as a condition
    if (class_of(value_type(depth)) == c_i32) return
    call number64(0_int64)
    call put(i_not_equal64)
  end subroutine truth

  ! Jumps to a part of a structure, if the value on top is not 0 or always
  subroutine go_to_part(instruction, s, p)
    integer, intent(in) :: instruction, s, p
    if (p > last_part(s)) then
      call two(instruction, deep - (part_level(s) + parts(s) - p))
    else
      call number32(p)
      call two(i_set, state)
      call two(instruction, deep - loop_level(s))
    end if
  end subroutine go_to_part

  subroutine go_to_label(instruction, label)
    integer, intent(in) :: instruction, label
    call go_to_part(instruction, root(inside(label_at(label))), part(label_at(label)))
  end subroutine go_to_label

  subroutine begin_part(s, p)
    integer, intent(in) :: s, p
    call put(i_end)
    deep = deep - 1
    last_part(s) = p
  end subroutine begin_part

  subroutine open_parts(list, s)
    type(code_list), intent(in) :: list
    integer, intent(in) :: s
    integer :: p, count, i, k
    integer(int64) :: n
    if (parts(s) == 0) return
    call number32(0)
    call two(i_set, state)
    call two(i_loop, no_value)
    deep = deep + 1
    loop_level(s) = deep
    if (list%op(s)%code == o_procedure .and. saves > 0) then
      call two(i_block, 5)                           ! ends with the place and the value of an exception
      call two(i_try, no_value)
      call two(1, 0)
      call two(0, 0)
      deep = deep + 2
    end if
    part_level(s) = deep
    count = parts(s)
    do p = 1, parts(s)
      call two(i_block, no_value)
    end do
    deep = deep + parts(s)
    do i = 1, tables
      if (cases(i)%root == s) count = count + cases(i)%length
    end do
    call two(i_get, state)
    call two(i_branch_table, count - 1)              ! the last one stands for all greater numbers
    do p = 0, parts(s) - 1
      call put_number(p)
    end do
    do i = 1, tables
      if (cases(i)%root /= s) cycle
      k = cases(i)%first
      n = list%op(k)%n
      do while (k <= cases(i)%last)
        if (list%op(k)%n == n) then
          call put_number(part(label_at(list%op(k)%a)))
          k = k + 1
        else
          call put_number(part(cases(i)%switch))
        end if
        n = n + 1
      end do
    end do
    call begin_part(s, 0)
  end subroutine open_parts

  subroutine close_parts(s)
    integer, intent(in) :: s
    if (parts(s) == 0) return
    if (part_level(s) /= loop_level(s)) call receive(s)
    call put(i_end)
    deep = deep - 1
  end subroutine close_parts

  subroutine receive(s)                              ! an exception, with place and value on the stack
    integer, intent(in) :: s
    call number64(0_int64)
    call put(i_return)
    call two(i_end, i_unreachable)
    call put(i_end)
    deep = deep - 2
    call put(i_low)
    call two(i_set, received)
    call two(i_tee, spare(c_i64))
    call put(i_low)
    call memory(i_load64, 0_int64)
    call two(i_get, frame)
    call put(i_without_sign)
    call put(i_not_equal64)
    call two(i_if, no_value)
    call two(i_get, spare(c_i64))
    call two(i_get, received)
    call put(i_with_sign)
    call two(i_throw, 0)
    call put(i_end)
    call two(i_get, spare(c_i64))
    call put(i_low)
    call memory(i_load64, 8_int64)
    call put(i_low)
    call two(i_set, state)
    call two(i_branch, deep - loop_level(s))
  end subroutine receive

  ! The place, an address on the stack, gets the frame and the part behind the call. The result is 0 now, later that of the exception
  subroutine save_place(i)
    integer, intent(in) :: i
    integer :: d, class
    call to_class((value_type(depth)), c_i32)
    call two(i_tee, target)
    call two(i_get, frame)
    call put(i_without_sign)
    call memory(i_store64, 0_int64)
    call two(i_get, target)
    call number64(int(part(i), int64))
    call memory(i_store64, 8_int64)
    do d = depth - 1, 1, -1
      class = class_on_stack(d)
      call two(i_set, spare(class))
      call two(i_get, frame)
      call two(i_get, spare(class))
      call memory(53 + class, kept_at + 8_int64*(d - 1))
    end do
    call number32(0)
    call two(i_set, received)
    call begin_part(root(here), part(i))
    do d = 1, depth - 1
      call two(i_get, frame)
      call memory(39 + class_on_stack(d), kept_at + 8_int64*(d - 1))
    end do
    call two(i_get, received)
  end subroutine save_place

  function class_on_stack(d) result(c)               ! an address can be shortened already
    integer, intent(in) :: d
    integer :: c
    c = class_of(value_type(d))
    if (value_from(d) == 0) return
    if (is_low(value_from(d))) c = c_i32
  end function class_on_stack

  ! ------ Operations

  subroutine write_procedure(list, first, last)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    integer :: i, body, bytes
    call find_structures(list, first, last)
    call find_parts(list, first, last)
    arguments = 0
    kept = 0
    depth = 0
    here = first
    do i = first, last
      call follow(list, i)
    end do
    procedures = procedures + 1
    if (function_of(list%op(first)%a) /= 0) call fail('a procedure is there twice')
    function_of(list%op(first)%a) = procedures
    call open_part(body)
    call put_number(4)                               ! the variables by their classes
    call two(5, class_code(c_i32))
    call two(1, class_code(c_i64))
    call two(1, class_code(c_f32))
    call two(1, class_code(c_f64))
    kept_at = 8*arguments + int(iand(list%op(first)%n + 7, -8_int64))
    bytes = kept_at + 8*kept
    call two(i_get_global, 0)
    call put(i_low)
    if (bytes > 0) then
      call number32(bytes)
      call put(i_subtract32)
    end if
    call two(i_set, frame)
    depth = 0
    deep = 0
    here = first
    call open_parts(list, first)
    do i = first + 1, last - 1
      call write_operation(list, i, bytes)
      call follow(list, i)
    end do
    call close_parts(first)
    call number64(0_int64)
    call put(i_end)
    call close_part(body)
  end subroutine write_procedure

  subroutine address_of_frame(low, distance)
    logical, intent(in) :: low
    integer(int64), intent(in) :: distance
    call two(i_get, frame)
    if (low) return                                  ! the load or store adds the distance
    if (distance /= 0) then
      call number32(int(distance))
      call put(i_add32)
    end if
    call put(i_without_sign)
  end subroutine address_of_frame

  function offset_of(list, d, bytes) result(offset)  ! what a load or store adds to the address, value d
    type(code_list), intent(in) :: list
    integer, intent(in) :: d, bytes
    integer(int64) :: offset
    integer :: from
    offset = 0
    from = value_from(d)
    if (from == 0) return
    if (list%op(from)%code == o_local) offset = 8*arguments + list%op(from)%n
    if (list%op(from)%code == o_parameter) offset = bytes + 8*list%op(from)%n
  end function offset_of

  subroutine write_operation(list, i, bytes)
    type(code_list), intent(in) :: list
    integer, intent(in) :: i, bytes
    integer :: code, type, class, s
    integer(int64) :: n
    code = list%op(i)%code
    type = list%op(i)%type
    n = list%op(i)%n
    select case (code)
    case (o_constant)
      call constant(type, n)
      call shorten(i, type)
    case (o_local)
      call address_of_frame(is_low(i), n + 8*arguments)
    case (o_parameter)
      call address_of_frame(is_low(i), bytes + 8*n)
    case (o_address, o_procedure_address)
      call put(i_constant64)
      if (code == o_address) call put_later(p_address, list%op(i)%a, n)
      if (code == o_procedure_address) call put_later(p_procedure, list%op(i)%a, n)
      call shorten(i, t_u64)
    case (o_load)
      if (value_from(depth) == 0) call to_class((value_type(depth)), c_i32)
      call memory(load_code(type), offset_of(list, depth, bytes))
      call shorten(i, type)
    case (o_store, o_assign)
      class = class_of(type)
      call to_class((value_type(depth)), class)
      if (value_from(depth - 1) == 0) then
        call two(i_set, spare(class))
        call to_class((value_type(depth - 1)), c_i32)
        call two(i_get, spare(class))
      end if
      if (code == o_assign) call two(i_tee, spare(class))
      call memory(store_code(type), offset_of(list, depth - 1, bytes))
      if (code == o_assign) then
        call two(i_get, spare(class))
        call shorten(i, type)
      end if
    case (o_duplicate)
      class = class_of(value_type(depth))
      call two(i_tee, spare(class))
      call two(i_get, spare(class))
      call shorten(i, (value_type(depth)))
    case (o_discard)
      call put(i_drop)
    case (o_add, o_subtract, o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right)
      call two_of_class(class_of(type))
      call put(calculation(code, type))
      if (code <= o_divide .or. code == o_shift_left) call wrap(type)
      call shorten(i, type)
    case (o_equal, o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal)
      call two_of_class(class_of(type))
      call put(comparison(code, type))
    case (o_negate)
      call to_class((value_type(depth)), class_of(type))
      select case (class_of(type))
      case (c_i32)
        call number32(-1)
        call put(i_multiply32)
        call wrap(type)
      case (c_i64)
        call number64(-1_int64)
        call put(i_multiply64)
      case (c_f32)
        call put(140)
      case (c_f64)
        call put(154)
      end select
      call shorten(i, type)
    case (o_square_root)
      if (type == t_f32) call put(145)
      if (type == t_f64) call put(159)
    case (o_convert)
      call to_class((value_type(depth)), class_of(list%op(i)%a))
      call convert(list%op(i)%a, type)
      call shorten(i, type)
    case (o_call, o_call_address)
      if (part(i) > 0) then
        call save_place(i)
      else
        call write_call(list%op(i))
        call shorten(i, type)
      end if
    case (o_return)
      if (type == t_none) call number64(0_int64)
      if (type /= t_none) call to_result(value_type(depth))
      call put(i_return)
    case (o_block, o_loop, o_if)
      if (code == o_if) call truth()
      if (is_dissolved(i)) then
        if (code == o_loop) call begin_part(root(i), part(i))
        if (code /= o_if) return
        call put(i_is_zero32)
        call go_to_part(i_branch_if, root(i), part(otherwise(list, i)))
        return
      end if
      deep = deep + 1
      level(i) = deep
      if (code == o_block) call two(i_block, no_value)
      if (code == o_loop) call two(i_loop, no_value)
      if (code == o_if) call two(i_if, result_code(type))
      call open_parts(list, i)
    case (o_else)
      if (is_dissolved(here)) then
        call go_to_part(i_branch, root(here), part(closing(here)))
        call begin_part(root(here), part(i))
      else
        call put(i_else)
      end if
    case (o_end)
      if (is_dissolved(here)) then
        call begin_part(root(here), part(i))
      else
        call close_parts(here)
        call put(i_end)
        deep = deep - 1
        call shorten(i, list%op(here)%type)
      end if
    case (o_branch, o_branch_if)
      if (code == o_branch_if) call truth()
      s = here
      do while (n > 0)
        s = inside(s)
        n = n - 1
      end do
      call go_to_structure(list%op(s)%code, i_branch + code - o_branch, s)
    case (o_label)
      if (depth > 0) call fail('a value on the stack at a label')
      call begin_part(root(here), part(i))
    case (o_jump)
      call go_to_label(i_branch, list%op(i)%a)
    case (o_switch)
      call write_switch(list, i)
    case (o_copy_memory)
      call to_class((value_type(depth)), c_i32)
      call two(i_set, spare(c_i32))
      call to_class((value_type(depth - 1)), c_i32)
      call two(i_set, target)
      call to_class((value_type(depth - 2)), c_i32)
      call two(i_get, target)
      call two(i_get, spare(c_i32))
      call two(i_more, 10)
      call two(0, 0)
    case (o_clear_memory)
      call to_class((value_type(depth)), c_i32)
      call two(i_set, spare(c_i32))
      call to_class((value_type(depth - 1)), c_i32)
      call number32(0)
      call two(i_get, spare(c_i32))
      call two(i_more, 11)
      call put(0)
    end select
  end subroutine write_operation

  subroutine shorten(i, type)                        ! the value just made, if it is an address for a load or store
    integer, intent(in) :: i, type
    if (is_low(i)) call to_class(type, c_i32)
  end subroutine shorten

  function result_code(type) result(r)
    integer, intent(in) :: type
    integer :: r
    r = no_value
    if (type /= t_none) r = class_code(class_of(type))
  end function result_code

  function otherwise(list, i) result(k)              ! the else of an if, or its end
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    integer :: k
    k = i + 1
    do while (k < closing(i))
      if (list%op(k)%code == o_else .and. inside(k) == i) return
      k = k + 1
    end do
  end function otherwise

  subroutine go_to_structure(code, instruction, s)   ! again into a loop, or behind a block
    integer, intent(in) :: code, instruction, s
    if (.not. is_dissolved(s)) then
      call two(instruction, deep - level(s))
    else if (code == o_loop) then
      call go_to_part(instruction, root(s), part(s))
    else
      call go_to_part(instruction, root(s), part(closing(s)))
    end if
  end subroutine go_to_structure

  subroutine write_switch(list, i)
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    integer :: k, t
    call to_class((value_type(depth)), c_i64)
    call two(i_set, spare(c_i64))
    t = 1
    k = i + 1
    do while (k <= i + list%op(i)%n)
      do while (t <= tables)                         ! the next one that contains k or stands behind it
        if (cases(t)%last >= k) exit
        t = t + 1
      end do
      call two(i_get, spare(c_i64))
      call number64((list%op(k)%n))
      if (t <= tables) then
        if (cases(t)%first == k) then
          call put(i_subtract64)
          call two(i_tee, spare(c_i64))
          call number64(int(cases(t)%length, int64))
          call put(i_less64)
          call two(i_if, no_value)
          call two(i_get, spare(c_i64))
          call put(i_low)
          call number32(cases(t)%start)
          call put(i_add32)
          call two(i_set, state)
          call two(i_branch, deep + 1 - loop_level(cases(t)%root))
          call put(i_end)
          call two(i_get, spare(c_i64))              ! the number again
          call number64((list%op(k)%n))
          call put(i_add64)
          call two(i_set, spare(c_i64))
          k = cases(t)%last + 1
          cycle
        end if
      end if
      call put(i_equal64)
      call go_to_label(i_branch_if, list%op(k)%a)
      k = k + 1
    end do
    if (part(i) > 0) call begin_part(root(here), part(i))
  end subroutine write_switch

  ! ------ Calls

  subroutine write_call(op)
    type(operation), intent(in) :: op
    integer :: k, d
    d = depth
    if (op%code == o_call_address) then
      call to_class((value_type(d)), c_i32)
      call two(i_set, target)
      d = d - 1
    end if
    do k = 0, int(op%n) - 1                          ! the last value is the first parameter
      call to_result(value_type(d - k))
      call two(i_set, spare(c_i64))
      call two(i_get, frame)
      call two(i_get, spare(c_i64))
      call memory(i_store64, 8_int64*k)
    end do
    call two(i_get, frame)
    call put(i_without_sign)
    call two(i_set_global, 0)
    if (op%code == o_call) then
      call put(i_call)
      call put_later(p_call, op%a, 0_int64)
    else
      call two(i_get, target)
      call two(i_call_address, 0)
      call put(0)
    end if
    if (op%type == t_none) then
      call put(i_drop)
    else
      call from_result(op%type)
    end if
  end subroutine write_call

  subroutine to_result(type)                         ! as i64
    integer, intent(in) :: type
    select case (class_of(type))
    case (c_f64)
      call put(i_bits64)
    case (c_f32)
      call put(i_bits32)
      call put(i_without_sign)
    case default
      call to_class(type, c_i64)
    end select
  end subroutine to_result

  subroutine from_result(type)
    integer, intent(in) :: type
    select case (class_of(type))
    case (c_i32)
      call put(i_low)
    case (c_f64)
      call put(i_real64)
    case (c_f32)
      call put(i_low)
      call put(i_real32)
    end select
  end subroutine from_result

  ! ------ Numbers of the instructions

  function load_code(type) result(r)
    integer, intent(in) :: type
    integer :: r
    select case (type)
    case (t_i8)
      r = 44
    case (t_u8)
      r = 45
    case (t_i16)
      r = 46
    case (t_u16)
      r = 47
    case default
      r = 39 + class_of(type)
    end select
  end function load_code

  function store_code(type) result(r)
    integer, intent(in) :: type
    integer :: r
    select case (type_bytes(type))
    case (1)
      r = 58
    case (2)
      r = 59
    case default
      r = 53 + class_of(type)
    end select
  end function store_code

  ! Add, subtract, multiply, divide, remainder with sign and without, and, or, xor, left, right with sign and without. The numbers
  ! of the divisions of reals stand in the place with sign
  function calculation(code, type) result(r)
    integer, intent(in) :: code, type
    integer, parameter :: start(4) = [106, 124, 146, 160]
    integer :: r
    r = start(class_of(type)) + code - o_add
    if (type_is_real(type)) return
    if (code > o_divide) r = r + 1
    if (code > o_remainder) r = r + 1
    if (.not. type_is_signed(type) .and. (code == o_divide .or. code == o_remainder .or. code == o_shift_right)) r = r + 1
  end function calculation

  ! Equal, not equal, less, greater, less or equal, greater or equal, for integers the last four with sign and without
  function comparison(code, type) result(r)
    integer, intent(in) :: code, type
    integer, parameter :: start(4) = [70, 81, 91, 97]
    integer :: r, k
    select case (code)
    case (o_equal)
      k = 0
    case (o_not_equal)
      k = 1
    case (o_less)
      k = 2
    case (o_greater)
      k = 3
    case (o_less_equal)
      k = 4
    case default
      k = 5
    end select
    r = start(class_of(type)) + k
    if (type_is_real(type) .or. k < 2) return
    r = r + k - 2
    if (.not. type_is_signed(type)) r = r + 1
  end function comparison

  subroutine convert(from, to)
    integer, intent(in) :: from, to
    integer :: k
    if (from == to) return
    if (type_is_real(from) .and. type_is_real(to)) then
      if (to == t_f32) call put(i_demote)
      if (to == t_f64) call put(i_promote)
    else if (type_is_real(to)) then                  ! from i32 and i64, with sign and without
      k = 178 + 5*(class_of(to) - c_f32) + 2*(class_of(from) - 1)
      if (.not. type_is_signed(from)) k = k + 1
      call put(k)
    else if (type_is_real(from)) then                ! to 64 bits, without a trap if the number is too large
      k = 4 + 2*(class_of(from) - c_f32)
      if (to == t_u64) k = k + 1
      call two(i_more, k)
      call to_class(t_u64, class_of(to))
      call wrap(to)
    else
      call to_class(from, class_of(to))
      if (type_bytes(from) < type_bytes(to) .and. (type_is_signed(to) .or. .not. type_is_signed(from))) return
      call wrap(to)
    end if
  end subroutine convert

  ! ------ The parts of the module

  subroutine close_module(table)
    type(name_table), intent(inout) :: table
    integer :: start, i, bodies, head, place
    call find_linux(table)
    call system_procedure(table, 'read_byte', 0)
    call system_procedure(table, 'write_byte', 1)
    call system_procedure(table, 'write_error_byte', 2)
    call system_procedure(table, 'get_memory', 3)
    call system_procedure(table, 'stop_program', 4)
    call system_procedure(table, 'restore_place', 5)
    do while (mod(data%length, 16) /= 0)
      call put_byte_to(data, 0)
    end do
    if (data%length + empty_bytes > stack_end - data_start - least_stack) call fail('more data than there is room for')
    call enter_text(table, 'start', start)
    call need_names(table%count)
    if (function_of(start) == 0) call fail('there is no procedure start')
    call open_part(place)                            ! the procedure run
    call put(0)
    call two(i_call, imports + function_of(start) - 1)
    call two(i_drop, i_end)
    call close_part(place)
    do i = 1, patches
      call close_number(patch(i))
    end do
    bodies = bytes_so_far()
    call write_head(bodies)
    head = bytes_so_far()
    call write_data_segments()
    call write_bytes(bodies + 1, head)
    call write_bytes(1, bodies)
    call write_bytes(head + 1, bytes_so_far())
  end subroutine close_module

  ! linux(number, 6 arguments) if the program calls it without having it, and handle(procedure, signal), by which a handler is called
  subroutine find_linux(table)
    type(name_table), intent(inout) :: table
    integer :: name, body, i
    imports = operations
    call enter_text(table, 'linux', name)
    call need_names(table%count)
    if (function_of(name) /= 0) return
    do i = 1, patches
      if (patch(i)%name == name .and. patch(i)%kind == p_call) imports = operations + 1
    end do
    if (imports == operations) return
    procedures = procedures + 1
    function_of(name) = procedures
    call open_part(body)
    call put(0)
    do i = 0, 6
      call two(i_get_global, 0)
      call put(i_low)
      call memory(i_load64, 8_int64*i)
    end do
    call two(i_call, operations)
    call put(i_end)
    call close_part(body)
    procedures = procedures + 1                      ! handle, the last one for now
    handler = procedures
    call open_part(body)
    call put(0)
    call two(i_get_global, 0)                        ! the signal is the argument, below the one that waits
    call number64(16_int64)
    call put(i_subtract64)
    call two(i_set_global, 0)
    call two(i_get_global, 0)
    call put(i_low)
    call two(i_get, 1)
    call memory(i_store64, 0_int64)
    call two(i_get, 0)
    call put(i_low)
    call two(i_call_address, 0)
    call put(0)
    call put(i_drop)
    call put(i_end)
    call close_part(body)
  end subroutine find_linux

  ! What a program gets from outside, as a procedure with its argument in memory. The last one throws the exception
  subroutine system_procedure(table, text, operation)
    type(name_table), intent(inout) :: table
    character(len=*), intent(in) :: text
    integer, intent(in) :: operation
    integer :: name, body
    call enter_text(table, text, name)
    call need_names(table%count)
    if (function_of(name) /= 0) return
    procedures = procedures + 1
    function_of(name) = procedures
    call open_part(body)
    call put(0)
    if (operation >= 1 .and. (operation < operations .or. has_places)) then
      call two(i_get_global, 0)
      call put(i_low)
      call memory(i_load64, 0_int64)
    end if
    if (operation < operations) call two(i_call, operation)
    if (operation == operations .and. has_places) then
      call two(i_get_global, 0)
      call put(i_low)
      call memory(i_load64, 8_int64)
      call two(i_throw, 0)
    end if
    if (operation /= 0 .and. operation /= 3) call number64(0_int64)
    call put(i_end)
    call close_part(body)
  end subroutine system_procedure

  subroutine close_number(p)
    type(open_number), intent(in) :: p
    integer(int64) :: value
    integer :: i
    select case (p%kind)
    case (p_call)
      value = imports + function_of(p%name) - 1
      if (function_of(p%name) == 0) value = -1
    case (p_procedure, p_data_procedure)
      if (function_of(p%name) == 0) call fail('the address of a procedure that is not there')
      if (table_place(p%name) == 0) then
        if (table_entries == size(in_table)) call enlarge(in_table)
        table_entries = table_entries + 1
        in_table(table_entries) = p%name
        table_place(p%name) = first_address + table_entries - 1
      end if
      value = table_place(p%name)
    case default
      value = -1
      if (place_of(p%name) > 0) value = data_start + place_of(p%name) - 1 + p%n
      if (empty_place(p%name) > 0) value = data_start + data%length + empty_place(p%name) - 1 + p%n
    end select
    if (value < 0 .or. value > 2147483647) call fail('a name without a place')
    if (p%kind == p_data_address .or. p%kind == p_data_procedure) then
      do i = 1, 4
        data%c(p%place + i) = achar(int(iand(ishft(value, 8 - 8*i), 255_int64)))
      end do
    else
      call set_number(p%place, int(value))
    end if
  end subroutine close_number

  subroutine open_section(number, place)
    integer, intent(in) :: number
    integer, intent(out) :: place
    call put(number)
    call open_part(place)
  end subroutine open_section

  subroutine put_name_text(text)
    character(len=*), intent(in) :: text
    integer :: i
    call put_number(len(text))
    do i = 1, len(text)
      call put(ichar(text(i:i)))
    end do
  end subroutine put_name_text

  subroutine import_procedure(text, type)
    character(len=*), intent(in) :: text
    integer, intent(in) :: type
    call put_name_text('fortos')
    call put_name_text(text)
    call two(0, type)
  end subroutine import_procedure

  subroutine export(text, kind, number)
    character(len=*), intent(in) :: text
    integer, intent(in) :: kind, number
    call put_name_text(text)
    call two(kind, number)
  end subroutine export

  subroutine write_head(bodies)                      ! everything in front of the procedures, whose bytes are given
    integer, intent(in) :: bodies
    integer, parameter :: magic(8) = [0, 97, 115, 109, 1, 0, 0, 0]
    ! Types: 0 every procedure of ffc and read, 1 write, error, stop, 2 more, 3 run, 4 the exception, 5 a block that receives it
    ! 6 linux, 7 handle
    integer, parameter :: types = 8
    integer, parameter :: type_text(42) = [96, 0, 1, 126, 96, 1, 126, 0, 96, 1, 126, 1, 126, 96, 0, 0, 96, 2, 126, 126, 0, &
                                           96, 0, 2, 126, 126, 96, 7, 126, 126, 126, 126, 126, 126, 126, 1, 126, &
                                           96, 2, 126, 126, 0]
    integer :: place, i
    do i = 1, size(magic)
      call put(magic(i))
    end do
    call open_section(1, place)
    call put_number(types)
    do i = 1, size(type_text)
      call put(type_text(i))
    end do
    call close_part(place)
    call open_section(2, place)
    call put_number(imports + 1)
    call import_procedure('read', 0)
    call import_procedure('write', 1)
    call import_procedure('error', 1)
    call import_procedure('more', 2)
    call import_procedure('stop', 1)
    if (imports > operations) call import_procedure('linux', 6)
    call put_name_text('fortos')
    call put_name_text('memory')
    call put(2)
    call two(0, 0)
    call close_part(place)
    call open_section(3, place)
    call put_number(procedures + 1)
    do i = 1, procedures
      if (imports > operations .and. i == handler) then
        call put(7)
      else
        call put(0)
      end if
    end do
    call put(3)
    call close_part(place)
    call open_section(4, place)
    call two(1, 112)
    call two(0, first_address + table_entries)
    call close_part(place)
    if (has_places) then
      call open_section(13, place)
      call put(1)
      call two(0, 4)
      call close_part(place)
    end if
    call open_section(6, place)
    call put(2)
    do i = 1, 2
      call two(class_code(c_i64), 1)
      call number64(0_int64)
      call put(i_end)
    end do
    call close_part(place)
    call open_section(7, place)
    call put(3 + imports - operations)
    if (imports > operations) call export('handle', 0, imports + handler - 1)
    call export('run', 0, imports + procedures)
    call export('sp', 3, 0)
    call export('t0', 3, 1)
    call close_part(place)
    if (table_entries > 0) then
      call open_section(9, place)
      call two(1, 0)
      call number32(first_address)
      call put(i_end)
      call put_number(table_entries)
      do i = 1, table_entries
        call put_number(imports + function_of(in_table(i)) - 1)
      end do
      call close_part(place)
    end if
    call open_section(10, place)
    call set_number(place, bodies + 5)
    call open_part(place)
    call set_number(place, procedures + 1)
  end subroutine write_head

  subroutine write_data_segments()                   ! without long rows of zeros
    integer, parameter :: gap = 16
    integer :: section, count, segments, first, last, behind, i
    call open_section(11, section)
    call open_part(count)
    segments = 0
    first = 1
    do while (first <= data%length)
      if (data%c(first) == achar(0)) then
        first = first + 1
        cycle
      end if
      last = first
      behind = first + 1
      do while (behind <= data%length .and. behind - last <= gap)
        if (data%c(behind) /= achar(0)) last = behind
        behind = behind + 1
      end do
      segments = segments + 1
      call put(0)
      call number32(data_start + first - 1)
      call put(i_end)
      call put_number(last - first + 1)
      do i = first, last
        call put(ichar(data%c(i)))
      end do
      first = behind
    end do
    call set_number(count, segments)
    call close_part(section)
  end subroutine write_data_segments

end module module_output
