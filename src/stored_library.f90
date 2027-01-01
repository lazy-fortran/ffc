! A library translated in advance: procedures as text for A2, and data as operations. The program gets those that it needs.
!
! Such a file begins with the interfaces of the modules in Fortran and a byte 0, which the front end reads as the end of the program. Then
! for each unit there are lines with
!   p name bytes, u name for each name that it uses, and the text       a procedure
!   l name 0                                                            a procedure whose module is not here
!   d name bytes, u name ..., and lines with code, type, n and number of the used name                 data
!   o name bytes, u name ..., and such lines                            a short procedure once more, for the optimiser.
!                                                                       It stands in place of a call and gets no code
module stored_library
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal, put_buffer, put_part
  use names, only: name_table, enter_name, put_name
  use ir, only: operation, code_list, open_code, add_operation, type_bytes, type_is_signed, t_none, o_address, &
                o_procedure_address, o_call, o_end_data, o_end_procedure, o_mark, o_take, o_release, o_data, o_fixed, &
                o_zeros, o_constant, o_load, o_local, o_parameter, o_vectors, o_candidate, o_elsewhere, o_shared, &
                o_variable, o_object, o_block, o_end, o_convert
  use a2_lines, only: a2_text
  use values, only: open_inlining, close_inlining
  use a2_output, only: write_unit, declare_name, move_data_text
  implicit none
  private
  public :: is_left_out
  public :: open_stored_library, read_stored_library, is_stored, mark_used_names, add_stored_data, add_stored_procedures
  public :: add_stored_body
  public :: write_members, write_stored_units, forget_stored_unit

  type(buffer) :: stored
  type(code_list) :: short_code                      ! of one procedure
  integer :: units, uses
  integer, allocatable :: unit_name(:), unit_kind(:), unit_first(:), unit_last(:)          ! characters of its text
  integer, allocatable :: first_use(:), used_name(:)           ! those of unit i begin at first_use(i) and end before that of i + 1
  logical, allocatable :: is_needed(:)               ! for each unit: the program uses it
  integer, allocatable :: unit_of(:), body_of(:)     ! for each name, 0: none
  integer(int64), parameter :: never_changes = 3     ! number of the object, see docs/ir.md of fortback
  integer, parameter :: longest_body = 200           ! instructions, as in values.f90 of fortback

contains

  subroutine open_stored_library()                   ! without any unit
    units = 0
    uses = 0
    allocate (unit_of(1))
    unit_of(1) = 0
    allocate (body_of(1))
    body_of(1) = 0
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
    deallocate (body_of)
    allocate (unit_of(table%count), body_of(table%count))
    do i = 1, table%count
      unit_of(i) = 0
      body_of(i) = 0
    end do
    do i = 1, units
      if (unit_kind(i) == ichar('o')) then
        body_of(unit_name(i)) = i
      else
        unit_of(unit_name(i)) = i
      end if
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

  subroutine forget_stored_unit(name, keeps_body)    ! because the program gets it from elsewhere. The body can still stand for calls
    integer, intent(in) :: name
    logical, intent(in) :: keeps_body
    if (is_stored(name)) unit_of(name) = 0
    if (.not. keeps_body .and. name <= size(body_of)) body_of(name) = 0
  end subroutine forget_stored_unit

  subroutine add_stored_body(code, name)             ! of a short procedure, the first time that the program calls it
    type(code_list), intent(inout) :: code
    integer, intent(in) :: name
    integer :: unit
    if (name > size(body_of)) return
    unit = body_of(name)
    if (unit == 0) return
    body_of(name) = 0
    call add_unit_operations(code, unit)
  end subroutine add_stored_body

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
    integer :: i
    do i = 1, units
      if (is_needed(i) .and. unit_kind(i) == ichar('d')) call add_unit_operations(data, i)
    end do
  end subroutine add_stored_data

  subroutine add_unit_operations(list, unit)
    type(code_list), intent(inout) :: list
    integer, intent(in) :: unit
    integer(int64) :: code, type, n, a
    integer :: at, name
    at = unit_first(unit)
    do while (at <= unit_last(unit))
      call read_number(at, code)
      call read_number(at, type)
      call read_number(at, n)
      call read_number(at, a)
      name = 0
      if (a == 1) name = unit_name(unit)
      if (a > 1) name = used_name(first_use(unit) + int(a) - 2)
      if (a < 0) name = int(-a)
      call add_operation(list, int(code), int(type), name, n)
    end do
  end subroutine add_unit_operations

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
    call write_bodies(code, data, table, number, out)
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

  subroutine write_bodies(code, data, table, number, out)        ! of the short procedures
    type(code_list), intent(in) :: code, data
    type(name_table), intent(in) :: table
    integer, intent(inout) :: number(:)
    type(buffer), intent(inout) :: out
    integer, allocatable :: data_of(:)               ! for each name: where its data begin
    integer :: i, first
    logical :: is_fit
    allocate (data_of(table%count))
    do i = 1, table%count
      data_of(i) = 0
    end do
    do i = 1, data%count
      if (data%op(i)%code == o_data) data_of(data%op(i)%a) = i
    end do
    call open_code(short_code)
    first = 1
    do i = 1, code%count
      if (code%op(i)%code /= o_end_procedure) cycle
      call copy_body(code, data, data_of, table, first, i, short_code, is_fit)
      if (is_fit) then
        call number_names(short_code, 1, short_code%count, number)
        stored%length = 0
        call write_operations(short_code, 1, short_code%count, number)
        call write_header(short_code, 1, short_code%count, table, 'o ', stored%length, number, out)
        call put_buffer(out, stored)
      end if
      first = i + 1
    end do
  end subroutine write_bodies

  function is_always_inserted(table, name) result(answer)        ! the functions that c_calls.f90 marks so
    type(name_table), intent(in) :: table
    integer, intent(in) :: name
    logical :: answer
    answer = starts_with(table, name, 'ffc_rt_fast.')
    if (.not. answer) answer = starts_with(table, name, 'ffc_rt_short.')
  end function is_always_inserted

  function starts_with(table, name, start) result(answer)
    type(name_table), intent(in) :: table
    integer, intent(in) :: name
    character(len=*), intent(in) :: start
    logical :: answer
    integer :: i
    answer = table%first(name + 1) - table%first(name) > len(start)
    if (.not. answer) return
    do i = 1, len(start)
      if (table%text%c(table%first(name) + i - 1) /= start(i:i)) answer = .false.
    end do
  end function starts_with

  !> Constants stand in it as numbers. is_fit: it names only procedures that it calls and constant arrays of modules
  subroutine copy_body(code, data, data_of, table, first, last, body, is_fit)
    type(code_list), intent(in) :: code, data
    integer, intent(in) :: data_of(:), first, last
    type(name_table), intent(in) :: table
    type(code_list), intent(inout) :: body
    logical, intent(out) :: is_fit
    type(operation) :: op
    integer(int64) :: n
    integer :: i, count, longest, places_known
    body%count = 0
    longest = longest_body
    places_known = 0
    if (is_always_inserted(table, code%op(first)%a)) then
      longest = 3*longest_body
      places_known = 1                               ! these procedures only calculate places inside their tables
    end if
    is_fit = .false.
    count = 0
    i = first
    do while (i <= last)
      op = code%op(i)
      select case (op%code)
      case (o_address)
        op = code%op(i + 1)
        if (op%code /= o_load) then                  ! of a constant array of a module
          if (.not. is_named(table, (code%op(i)%a)) .or. data_of(code%op(i)%a) == 0) return
          if (data%op(data_of(code%op(i)%a) + 1)%code /= o_fixed) return
          call add_operation(body, o_address, code%op(i)%type, code%op(i)%a, code%op(i)%n)
          call add_operation(body, o_object, t_none, places_known, never_changes)
          i = i + 1
          cycle
        end if
        call find_number(data, data_of(code%op(i)%a), code%op(i)%n, op%type, n, is_fit)
        if (.not. is_fit) return
        is_fit = .false.
        call add_operation(body, o_constant, op%type, 0, n)
        i = i + 2
        cycle
      case (o_procedure_address, o_mark, o_take, o_release, o_candidate, o_elsewhere, o_shared)
        return
      case (o_vectors)                               ! the procedure around it has its own
        i = i + 1
        cycle
      case (o_local)
        if (op%n < 8) return                         ! the address of the whole local memory
      case (o_parameter)
        if (code%op(i + 1)%code /= o_load) return
      end select
      if (op%code >= o_load .and. op%code /= o_variable .and. op%code /= o_object .and. op%code /= o_block .and. &
          op%code /= o_end .and. op%code /= o_convert) count = count + 1
      if (count > longest) return
      call add_operation(body, op%code, op%type, op%a, op%n)
      if (i == first) call add_operation(body, o_elsewhere, t_none, 0, 0_int64)
      i = i + 1
    end do
    is_fit = .true.
  end subroutine copy_body

  function is_named(table, name) result(answer)      ! in the source. The others begin with a point
    type(name_table), intent(in) :: table
    integer, intent(in) :: name
    logical :: answer
    answer = table%text%c(table%first(name)) /= '.'
  end function is_named

  !> What a load of this type finds in data that no program changes
  subroutine find_number(data, start, place, type, n, is_known)
    type(code_list), intent(in) :: data
    integer, intent(in) :: start, type
    integer(int64), intent(in) :: place
    integer(int64), intent(out) :: n
    logical, intent(out) :: is_known
    integer(int64) :: word, at, bytes, count
    integer :: i, k
    n = 0
    is_known = .false.
    if (start == 0) return
    if (data%op(start + 1)%code /= o_fixed) return
    count = type_bytes(type)
    if (place < 0 .or. count < 1 .or. count > 8) return
    at = 0
    i = start + 2
    do while (data%op(i)%code == o_constant .or. data%op(i)%code == o_zeros)
      word = 0
      bytes = data%op(i)%n
      if (data%op(i)%code == o_constant) then
        word = bytes
        bytes = type_bytes(data%op(i)%type)
      end if
      do k = 0, int(min(bytes, 8_int64)) - 1
        if (at + k < place .or. at + k >= place + count) cycle
        n = ior(n, ishft(iand(ishft(word, -8*k), 255_int64), int(8*(at + k - place))))
      end do
      at = at + bytes
      i = i + 1
    end do
    is_known = place + count <= at
    if (.not. type_is_signed(type) .or. count == 8) return
    if (n >= ishft(1_int64, int(8*count) - 1)) n = n - ishft(1_int64, int(8*count))
  end subroutine find_number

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
      if (i == first .or. uses_name(list%op(i))) then
        a = number(list%op(i)%a)
      else
        a = -list%op(i)%a                            ! no name, but a type or a label
      end if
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
