! The intermediate representation as text: one operation per line, see docs/ir.md.
module ir_text
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal
  use names, only: name_table, enter_name, put_name
  use ir, only: code_list, add_operation, operation_count, operation_name, operation_form, type_count, type_name, t_none
  implicit none
  private
  public :: write_ir, read_ir

  type(buffer) :: line, message

contains

  subroutine write_ir(list, table, out)
    type(code_list), intent(in) :: list
    type(name_table), intent(in) :: table
    type(buffer), intent(inout) :: out
    integer :: i, k, code
    do i = 1, list%count
      code = list%op(i)%code
      call put_text(out, operation_name(code)(1:len_trim(operation_name(code))))
      do k = 1, len_trim(operation_form(code))
        if (operation_form(code)(k:k) == 'r' .and. list%op(i)%type == t_none) cycle
        call put_text(out, ' ')
        select case (operation_form(code)(k:k))
        case ('m')
          call put_name(out, table, list%op(i)%a)
        case ('l')
          call put_decimal(out, int(list%op(i)%a, int64))
        case ('n')
          call put_decimal(out, list%op(i)%n)
        case ('f')
          call put_type(out, list%op(i)%a)
        case default
          call put_type(out, list%op(i)%type)
        end select
      end do
      call put_byte_to(out, 10)
    end do
  end subroutine write_ir

  subroutine put_type(out, t)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: t
    call put_text(out, type_name(t)(1:len_trim(type_name(t))))
  end subroutine put_type

  subroutine read_ir(list, table)                    ! the whole input
    type(code_list), intent(inout) :: list
    type(name_table), intent(inout) :: table
    external :: get_byte
    integer :: byte, lines
    logical :: correct
    call open_buffer(line, 200)
    lines = 0
    call get_byte(byte)
    do while (byte >= 0)
      if (byte /= 10) call put_byte_to(line, byte)
      if (byte == 10) then
        lines = lines + 1
        call read_ir_line(line%c(1:line%length), list, table, correct)
        if (.not. correct) call reject(lines)
        line%length = 0
      end if
      call get_byte(byte)
    end do
  end subroutine read_ir

  subroutine reject(lines)
    integer, intent(in) :: lines
    external :: put_error_byte
    integer :: k
    call open_buffer(message, 200)
    call put_text(message, 'line ')
    call put_decimal(message, int(lines, int64))
    call put_text(message, ' is not an operation')
    call put_byte_to(message, 10)
    do k = 1, message%length
      call put_error_byte(ichar(message%c(k)))
    end do
    stop 1
  end subroutine reject

  ! Adds the operation in a line. Empty lines and text behind ! have no meaning
  subroutine read_ir_line(line, list, table, correct)
    character(len=1), intent(in) :: line(:)
    type(code_list), intent(inout) :: list
    type(name_table), intent(inout) :: table
    logical, intent(out) :: correct
    integer :: first, last, code, k, type, a, i
    integer(int64) :: n, number
    correct = .true.
    last = 0
    call next_word(line, first, last)
    if (last < first) return
    correct = .false.
    code = 0
    do i = 1, operation_count
      if (is_word(line, first, last, operation_name(i))) code = i
    end do
    if (code == 0) return
    type = t_none
    a = 0
    n = 0
    do k = 1, len_trim(operation_form(code))
      call next_word(line, first, last)
      if (last < first) then
        if (operation_form(code)(k:k) /= 'r') return
        cycle
      end if
      select case (operation_form(code)(k:k))
      case ('m')
        call enter_name(table, line(first:last), a)
      case ('l')
        call read_number(line, first, last, number, correct)
        if (.not. correct) return
        a = int(number)
      case ('n')
        call read_number(line, first, last, number, correct)
        if (.not. correct) return
        n = number
      case ('f')
        a = type_at(line, first, last)
        if (a == t_none) return
      case default
        type = type_at(line, first, last)
        if (type == t_none) return
      end select
    end do
    call next_word(line, first, last)
    correct = last < first
    if (correct) call add_operation(list, code, type, a, n)
  end subroutine read_ir_line

  subroutine next_word(line, first, last)            ! last < first: there is none
    character(len=1), intent(in) :: line(:)
    integer, intent(out) :: first
    integer, intent(inout) :: last
    first = last + 1
    do while (first <= size(line))
      if (line(first) /= ' ') exit
      first = first + 1
    end do
    last = first - 1
    do while (last < size(line))
      if (line(last + 1) == ' ' .or. line(last + 1) == '!') exit
      last = last + 1
    end do
  end subroutine next_word

  function is_word(line, first, last, word) result(r)
    character(len=1), intent(in) :: line(:)
    integer, intent(in) :: first, last
    character(len=*), intent(in) :: word
    logical :: r
    integer :: i
    r = .false.
    if (len_trim(word) /= last - first + 1) return
    do i = 1, len_trim(word)
      if (word(i:i) /= line(first + i - 1)) return
    end do
    r = .true.
  end function is_word

  function type_at(line, first, last) result(t)
    character(len=1), intent(in) :: line(:)
    integer, intent(in) :: first, last
    integer :: t, i
    t = t_none
    do i = 1, type_count
      if (is_word(line, first, last, type_name(i))) t = i
    end do
  end function type_at

  subroutine read_number(line, first, last, n, correct)
    character(len=1), intent(in) :: line(:)
    integer, intent(in) :: first, last
    integer(int64), intent(out) :: n
    logical, intent(out) :: correct
    integer :: i, start
    start = first
    if (line(first) == '-') start = first + 1
    n = 0
    correct = start <= last
    do i = start, last
      if (line(i) < '0' .or. line(i) > '9') then
        correct = .false.
        return
      end if
      n = 10*n - (ichar(line(i)) - 48)               ! negative, because the smallest number has no positive counterpart
    end do
    if (start == first) n = -n
  end subroutine read_number

end module ir_text
