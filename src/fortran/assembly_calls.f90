! A procedure that the program calls but does not contain is assembly of FortOS. It expects arguments like those of F1, see docs/f1.md: each is
! the address of 8 bytes with a number, or of an address and a number of elements or characters. The last argument is on top of the others. t6 is the address of the data, which begin with the table of operations. The label is x_NAME.
!
! For each of them the output has one procedure with the name that ffc calls. It converts the arguments and calls the assembly.
module assembly_calls
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, put_text, put_byte_to, put_hexadecimal
  use names, only: put_name
  use fortran_tokens, only: spelling
  use messages, only: reject
  use symbols, only: symbol, scope, entry, types, b_character, b_real, intent_in
  use fortran_layout, only: d_address, d_length, d_lower, d_extent, d_stride, dimension_place, bytes_of, c_name
  implicit none
  private
  public :: open_assembly_calls, note_call, note_procedure, write_assembly_calls, line, with_number, end_line, outside, &
               calls, is_inside

  integer, parameter :: outside_limit = 5000
  integer :: outside(outside_limit), given(outside_limit), calls         ! procedure that is called, number of its arguments
  integer :: inside(outside_limit), procedures       ! external procedures in the program

contains

  subroutine open_assembly_calls()
    calls = 0
    procedures = 0
  end subroutine open_assembly_calls

  subroutine note_call(s, count)
    integer, intent(in) :: s, count                  ! count is only needed if the arguments are not known
    integer :: i
    if (.not. symbol(s)%is_external) return
    do i = 1, calls
      if (symbol(outside(i))%place == symbol(s)%place) return
    end do
    if (calls == outside_limit) call reject(symbol(s)%token, 'too many external procedures')
    calls = calls + 1
    outside(calls) = s
    given(calls) = count
  end subroutine note_call

  subroutine note_procedure(s)
    integer, intent(in) :: s
    if (s == 0) return
    if (.not. symbol(s)%is_external .and. c_name(s) == 0) return
    if (procedures == outside_limit) call reject(symbol(s)%token, 'too many external procedures')
    procedures = procedures + 1
    inside(procedures) = int(symbol(s)%place)
  end subroutine note_procedure

  subroutine write_assembly_calls(out)
    type(buffer), intent(inout) :: out
    integer :: i
    do i = 1, calls
      if (.not. is_inside(i)) call write_bridge(out, outside(i), given(i))
    end do
  end subroutine write_assembly_calls

  function is_inside(i) result(answer)               ! the procedure of call i is a part of the program
    integer, intent(in) :: i
    logical :: answer
    integer :: k
    answer = .false.
    do k = 1, procedures
      if (inside(k) == symbol(outside(i))%place) answer = .true.
    end do
  end function is_inside

  subroutine write_bridge(out, s, count)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: s, count
    integer :: e, i, arguments
    integer(int64) :: place, copy                    ! of an argument, of an allocatable array for the assembly
    logical :: is_known
    is_known = symbol(s)%arguments >= 0
    arguments = count
    if (is_known) arguments = symbol(s)%arguments
    call put_text(out, ':')
    call put_name(out, spelling, int(symbol(s)%place))
    call end_line(out)
    call line(out, 'push t7')
    call line(out, 'stack_to t7')
    call with_number(out, 'reserve', 16_int64*arguments + 16)
    call line(out, '48 89 1c 24')                    ! mov [rsp], rbx. mov [rsp + 8], rbp: ffc keeps values there, assembly need not
    call line(out, '48 89 6c 24 08')
    call line(out, 'address t1 data_start')
    call line(out, 'add t6 t1')
    place = 16
    copy = 0
    e = 0
    if (is_known .and. arguments > 0) e = scope(symbol(s)%inner)%first
    do i = 1, arguments
      copy = copy - 16
      if (is_known) then
        call push_argument(out, entry(e)%symbol, place, copy)
        e = entry(e)%next
      else
        call with_number(out, 'load64 t0 t7', place)
        call line(out, 'push t0')
        place = place + 8
      end if
    end do
    call put_text(out, 'call x_')
    call put_name(out, spelling, symbol(s)%name)
    call end_line(out)
    call line(out, 'address t1 data_start')
    call line(out, 'subtract t6 t1')
    place = 16
    copy = 0
    if (is_known .and. arguments > 0) e = scope(symbol(s)%inner)%first
    do i = 1, arguments
      copy = copy - 16
      if (is_known) then
        call store_argument(out, entry(e)%symbol, place, copy)
        e = entry(e)%next
      end if
    end do
    if (symbol(s)%result > 0 .and. types(symbol(s)%type)%base == b_real .and. types(symbol(s)%type)%kind <= 8) &
      call line(out, '66 49 0f 6e c0')               ! movq xmm0, t0
    call register_back(out, '49 8b 9f', -16_int64*arguments - 16)      ! mov rbx, [t7 + n]. mov rbp, [t7 + n]
    call register_back(out, '49 8b af', -16_int64*arguments - 8)
    call line(out, 'stack_from t7')
    call line(out, 'pop t7')
    call line(out, 'return')
  end subroutine write_bridge

  subroutine register_back(out, instruction, place)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: instruction
    integer(int64), intent(in) :: place
    integer :: i
    call put_text(out, instruction)
    do i = 1, 4
      call put_text(out, ' ')
      call put_hexadecimal(out, ishft(place, 8 - 8*i), 2)
    end do
    call end_line(out)
  end subroutine register_back

  subroutine push_argument(out, a, place, copy)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: a
    integer(int64), intent(inout) :: place
    integer(int64), intent(in) :: copy
    if (symbol(a)%rank > 0) then
      if (types(symbol(a)%type)%base /= b_character .and. bytes_of(symbol(a)%type) /= 8) &
        call reject(symbol(a)%token, 'array of these elements not supported in assembly')
      call with_number(out, 'load64 t1 t7', place)
      call with_number(out, 'load64 t0 t1', int(d_address, int64))
      call with_number(out, 'store64 t0 t7', copy)
      call with_number(out, 'load64 t0 t1', int(dimension_place(1, d_extent), int64))
      call with_number(out, 'store64 t0 t7', copy + 8)
    else if (types(symbol(a)%type)%base == b_character) then
      call with_number(out, 'load32 t0 t7', place)
      call with_number(out, 'store64 t0 t7', copy + 8)
      place = place + 8
      call with_number(out, 'load64 t0 t7', place)
      call with_number(out, 'store64 t0 t7', copy)
    else
      call with_number(out, 'load64 t1 t7', place)
      if (bytes_of(symbol(a)%type) == 8) then
        call line(out, 'load64 t0 t1 0')
      else if (bytes_of(symbol(a)%type) /= 4) then
        call reject(symbol(a)%token, 'argument of this type not supported in assembly')
      else
        call line(out, 'load32 t0 t1 0')
        call line(out, 'extend32 t0')
      end if
      call with_number(out, 'store64 t0 t7', copy)
    end if
    call line(out, 'copy t0 t7')
    call with_number(out, 'add_number t0', copy)
    call line(out, 'push t0')
    place = place + 8
  end subroutine push_argument

  subroutine store_argument(out, a, place, copy)     ! what the assembly has changed. t0 is the result
    type(buffer), intent(inout) :: out
    integer, intent(in) :: a
    integer(int64), intent(inout) :: place
    integer(int64), intent(in) :: copy
    integer(int64) :: bytes
    bytes = bytes_of(symbol(a)%type)
    if (symbol(a)%is_allocatable) then
      call with_number(out, 'load64 t1 t7', place)
      call with_number(out, 'load64 t2 t7', copy)
      call with_number(out, 'store64 t2 t1', int(d_address, int64))
      call with_number(out, 'load64 t2 t7', copy + 8)
      call with_number(out, 'store64 t2 t1', int(dimension_place(1, d_extent), int64))
      call line(out, 'set t2 1')
      call with_number(out, 'store64 t2 t1', int(dimension_place(1, d_lower), int64))
      call with_number(out, 'set t2', bytes)
      call with_number(out, 'store64 t2 t1', int(dimension_place(1, d_stride), int64))
      call with_number(out, 'store64 t2 t1', int(d_length, int64))
    else if (symbol(a)%rank == 0 .and. types(symbol(a)%type)%base == b_character) then
      place = place + 8
    else if (symbol(a)%rank == 0 .and. symbol(a)%intent /= intent_in) then
      call with_number(out, 'load64 t1 t7', place)
      call with_number(out, 'load64 t2 t7', copy)
      if (bytes == 8) then
        call line(out, 'store64 t2 t1 0')
      else
        call line(out, 'store32 t2 t1 0')
      end if
    end if
    place = place + 8
  end subroutine store_argument

  ! ------ Lines

  subroutine line(out, text)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: text
    call put_text(out, text)
    call end_line(out)
  end subroutine line

  subroutine with_number(out, text, number)          ! 32 bits
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: text
    integer(int64), intent(in) :: number
    call put_text(out, text)
    call put_text(out, ' ')
    call put_hexadecimal(out, iand(number, 4294967295_int64), 0)
    call end_line(out)
  end subroutine with_number

  subroutine end_line(out)
    type(buffer), intent(inout) :: out
    call put_byte_to(out, 10)
  end subroutine end_line

end module assembly_calls
