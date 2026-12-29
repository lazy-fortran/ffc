! A library translated in advance: procedures as text for A2, and data as operations. The program gets those that it needs.
!
! Such a file begins with the interfaces of the modules in Fortran and a byte 0, which the front end reads as the end of the program. Then
! for each unit there are lines with
!   p name bytes, u name for each name that it uses, and the text       a procedure
!   l name 0                                                            a procedure whose module is not here
!   d name bytes, u name ..., and lines with code, type, n and number of the used name                 data
module stored_library
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal, put_buffer, put_part
  use names, only: name_table, enter_name, put_name
  use ir, only: operation, code_list, add_operation, o_address, o_procedure_address, o_call, o_end_data, o_end_procedure, &
                o_mark, o_release
  use a2_lines, only: a2_text
  use values, only: open_inlining, close_inlining
  use a2_output, only: write_unit, declare_name, move_data_text
  implicit none
  private
  public :: is_left_out
  public :: open_stored_library, read_stored_library, is_stored, mark_used_names, add_stored_data, add_stored_procedures
  public :: write_members, write_stored_units, forget_stored_unit

  type(buffer) :: stored
  integer :: units, uses
  integer, allocatable :: unit_name(:), unit_kind(:), unit_first(:), unit_last(:)          ! characters of its text
  integer, allocatable :: first_use(:), used_name(:)           ! those of unit i begin at first_use(i) and end before that of i + 1
  logical, allocatable :: is_needed(:)               ! for each unit: the program uses it
  integer, allocatable :: unit_of(:)                 ! for each name, 0: none

contains

  subroutine open_stored_library()                   ! without any unit
    units = 0
    uses = 0
    allocate (unit_of(1))
    unit_of(1) = 0
    allocate (is_needed(1))
  end subroutine open_stored_library

  ! ------ Reading

  subroutine read_stored_library(table)              ! what the input still has
    type(name_table), intent(inout) :: table
    external :: get_byte
    integer :: byte, at, i, lines
    call open_buffer(stored, 2000000)
    call get_byte(byte)
    do while (byte >= 0)
      call put_byte_to(stored, byte)
      call get_byte(byte)
    end do
    lines = 1
    do i = 1, stored%length
      if (stored%c(i) == achar(10)) lines = lines + 1
    end do
    deallocate (is_needed)
    allocate (is_needed(lines))
    allocate (unit_name(lines), unit_kind(lines), unit_first(lines), unit_last(lines), first_use(lines + 1), used_name(lines))
    at = 1
    do while (at <= stored%length)
      call read_unit(table, at)
    end do
    first_use(units + 1) = uses + 1
    deallocate (unit_of)
    allocate (unit_of(table%count))
    do i = 1, table%count
      unit_of(i) = 0
    end do
    do i = 1, units
      unit_of(unit_name(i)) = i
    end do
  end subroutine read_stored_library

  subroutine read_unit(table, at)
    type(name_table), intent(inout) :: table
    integer, intent(inout) :: at
    integer(int64) :: bytes
    units = units + 1
    is_needed(units) = .false.
    unit_kind(units) = ichar(stored%c(at))
    at = at + 2
    call read_word(table, at, unit_name(units))
    call read_number(at, bytes)
    first_use(units) = uses + 1
    do while (stored%c(at) == 'u')
      uses = uses + 1
      at = at + 2
      call read_word(table, at, used_name(uses))
    end do
    at = at + 1                                      ! the empty line in front of the text
    unit_first(units) = at
    at = at + int(bytes)
    unit_last(units) = at - 1
  end subroutine read_unit

  subroutine read_word(table, at, name)              ! and the character behind it
    type(name_table), intent(inout) :: table
    integer, intent(inout) :: at
    integer, intent(out) :: name
    integer :: first
    first = at
    do while (stored%c(at) /= ' ' .and. stored%c(at) /= achar(10))
      at = at + 1
    end do
    call enter_name(table, stored%c(first:at - 1), name)
    at = at + 1
  end subroutine read_word

  subroutine read_number(at, value)                  ! the same for a decimal number
    integer, intent(inout) :: at
    integer(int64), intent(out) :: value
    logical :: is_negative
    is_negative = stored%c(at) == '-'
    if (is_negative) at = at + 1
    value = 0
    do while (stored%c(at) /= ' ' .and. stored%c(at) /= achar(10))
      value = 10*value - (ichar(stored%c(at)) - 48)  ! below 0, as the smallest number has no positive one
      at = at + 1
    end do
    if (.not. is_negative) value = -value
    at = at + 1
  end subroutine read_number

  ! ------ For a program

  function is_stored(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (name > size(unit_of)) return
    if (unit_of(name) > 0) answer = unit_kind(unit_of(name)) /= ichar('l')
  end function is_stored

  function is_left_out(name) result(answer)          ! a procedure of a module that the command ffc has left out
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (name > size(unit_of)) return
    if (unit_of(name) > 0) answer = unit_kind(unit_of(name)) == ichar('l')
  end function is_left_out

  subroutine forget_stored_unit(name)                ! because the program gets it from elsewhere
    integer, intent(in) :: name
    if (is_stored(name)) unit_of(name) = 0
  end subroutine forget_stored_unit

  subroutine mark_used_names(name, is_used, waiting, count)      ! that the unit mentions. The new ones are added to waiting
    integer, intent(in) :: name
    logical, intent(inout) :: is_used(:)
    integer, intent(inout) :: waiting(:), count
    integer :: i, unit
    if (.not. is_stored(name)) return
    unit = unit_of(name)
    is_needed(unit) = .true.
    do i = first_use(unit), first_use(unit + 1) - 1
      if (is_used(used_name(i))) cycle
      is_used(used_name(i)) = .true.
      count = count + 1
      waiting(count) = used_name(i)
    end do
  end subroutine mark_used_names

  subroutine add_stored_data(data)                   ! that the program needs
    type(code_list), intent(inout) :: data
    integer(int64) :: code, type, n, a
    integer :: i, at, name
    do i = 1, units
      if (.not. is_needed(i) .or. unit_kind(i) /= ichar('d')) cycle
      at = unit_first(i)
      do while (at <= unit_last(i))
        call read_number(at, code)
        call read_number(at, type)
        call read_number(at, n)
        call read_number(at, a)
        name = 0
        if (a == 1) name = unit_name(i)
        if (a > 1) name = used_name(first_use(i) + int(a) - 2)
        call add_operation(data, int(code), int(type), name, n)
      end do
    end do
  end subroutine add_stored_data

  subroutine add_stored_procedures(text)             ! that the program needs
    type(buffer), intent(inout) :: text
    integer :: i
    do i = 1, units
      if (.not. is_needed(i) .or. unit_kind(i) /= ichar('p')) cycle
      call put_part(text, stored, unit_first(i), unit_last(i))
    end do
  end subroutine add_stored_procedures

  ! ------ Writing

  subroutine write_stored_units(code, data, table, out)
    type(code_list), intent(in) :: code, data
    type(name_table), intent(in) :: table
    type(buffer), intent(inout) :: out
    integer, allocatable :: number(:)                ! of a used name in the present unit, 0: not used yet
    integer :: i, first
    allocate (number(table%count))
    do i = 1, table%count
      number(i) = 0
    end do
    call open_buffer(stored, 100000)
    first = 1
    call open_inlining(code, table%count)
    do i = 1, code%count
      if (code%op(i)%code /= o_end_procedure) cycle
      a2_text%length = 0
      call write_unit(code, first, i, table)
      call write_header(code, first, i, table, 'p ', a2_text%length, number, out)
      call put_buffer(out, a2_text)
      first = i + 1
    end do
    call close_inlining()
    first = 1
    do i = 1, data%count
      if (data%op(i)%code /= o_end_data) cycle
      call number_names(data, first, i, number)
      stored%length = 0
      call write_operations(data, first, i, number)
      call write_header(data, first, i, table, 'd ', stored%length, number, out)
      call put_buffer(out, stored)
      first = i + 1
    end do
  end subroutine write_stored_units

  ! The same for an archive: each procedure and each group of data becomes an object file, whose text begins with the line .member
  subroutine write_members(code, data, table, out)
    type(code_list), intent(in) :: code, data
    type(name_table), intent(in) :: table
    type(buffer), intent(inout) :: out
    integer :: i, first
    first = 1
    call open_inlining(code, table%count)
    do i = 1, code%count
      if (code%op(i)%code /= o_end_procedure) cycle
      a2_text%length = 0
      call declare_name('.global ', table, code%op(first)%a)
      call write_unit(code, first, i, table)
      call put_text(out, '.member')
      call put_byte_to(out, 10)
      call put_buffer(out, a2_text)
      first = i + 1
    end do
    call close_inlining()
    a2_text%length = 0
    first = 1
    do i = 1, data%count
      if (data%op(i)%code /= o_end_data) cycle
      call declare_name('.global ', table, data%op(first)%a)
      call write_unit(data, first, i, table)
      call put_text(out, '.member')
      call put_byte_to(out, 10)
      call put_buffer(out, a2_text)
      call move_data_text(out)
      a2_text%length = 0
      first = i + 1
    end do
  end subroutine write_members

  function uses_name(op) result(answer)
    type(operation), intent(in) :: op
    logical :: answer
    answer = op%code == o_address .or. op%code == o_procedure_address .or. op%code == o_call .or. &
             (op%code >= o_mark .and. op%code <= o_release)
  end function uses_name

  subroutine number_names(list, first, last, number) ! from 2 in the order of their first use. 1 is the unit itself
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    integer, intent(inout) :: number(:)
    integer :: i, highest
    highest = 1
    number(list%op(first)%a) = 1
    do i = first + 1, last
      if (.not. uses_name(list%op(i))) cycle
      if (number(list%op(i)%a) > 0) cycle
      highest = highest + 1
      number(list%op(i)%a) = highest
    end do
  end subroutine number_names

  subroutine write_operations(list, first, last, number)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last, number(:)
    integer :: i
    integer(int64) :: a
    do i = first, last
      a = 0
      if (i == first .or. uses_name(list%op(i))) a = number(list%op(i)%a)
      call put_number(int(list%op(i)%code, int64), 32)
      call put_number(int(list%op(i)%type, int64), 32)
      call put_number(list%op(i)%n, 32)
      call put_number(a, 10)
    end do
  end subroutine write_operations

  subroutine put_number(n, behind)
    integer(int64), intent(in) :: n
    integer, intent(in) :: behind
    call put_decimal(stored, n)
    call put_byte_to(stored, behind)
  end subroutine put_number

  subroutine write_header(list, first, last, table, kind, bytes, number, out)
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last, bytes
    type(name_table), intent(in) :: table
    character(len=*), intent(in) :: kind
    integer, intent(inout) :: number(:)              ! 0 again behind this
    type(buffer), intent(inout) :: out
    integer :: i, next
    call number_names(list, first, last, number)
    call put_text(out, kind)
    call put_name(out, table, list%op(first)%a)
    call put_text(out, ' ')
    call put_decimal(out, int(bytes, int64))
    call put_byte_to(out, 10)
    number(list%op(first)%a) = 0
    next = 2
    do i = first + 1, last
      if (.not. uses_name(list%op(i))) cycle
      if (number(list%op(i)%a) /= next) cycle
      call put_text(out, 'u ')
      call put_name(out, table, list%op(i)%a)
      call put_byte_to(out, 10)
      number(list%op(i)%a) = 0
      next = next + 1
    end do
    call put_byte_to(out, 10)
  end subroutine write_header

end module stored_library
