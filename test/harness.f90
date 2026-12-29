module test_harness
  use iso_fortran_env, only: error_unit
  implicit none
  private
  public :: argument, read_bytes, write_bytes, run_capture, run_bytes, equal_bytes, contains_text, &
    file_exists, line_count, line_at, basename, fail

contains

  function argument(number) result(value)
    integer, intent(in) :: number
    character(len=:), allocatable :: value
    integer :: length, status
    call get_command_argument(number, length=length, status=status)
    if (status /= 0 .or. length == 0) call fail("missing argument")
    allocate(character(len=length) :: value)
    call get_command_argument(number, value=value, status=status)
    if (status /= 0) call fail("cannot read argument")
  end function

  function read_bytes(path) result(bytes)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: bytes
    integer :: unit, size, status
    open(newunit=unit, file=path, access="stream", form="unformatted", status="old", iostat=status)
    if (status /= 0) call fail("cannot open "//path)
    inquire(unit=unit, size=size)
    allocate(character(len=size) :: bytes)
    if (size > 0) read(unit, iostat=status) bytes
    close(unit)
    if (status /= 0) call fail("cannot read "//path)
  end function

  subroutine write_bytes(path, bytes)
    character(len=*), intent(in) :: path, bytes
    integer :: unit, status
    open(newunit=unit, file=path, access="stream", form="unformatted", status="replace", iostat=status)
    if (status /= 0) call fail("cannot open "//path)
    if (len(bytes) > 0) write(unit, iostat=status) bytes
    close(unit)
    if (status /= 0) call fail("cannot write "//path)
  end subroutine

  subroutine run_capture(command, input, output, error, status)
    character(len=*), intent(in) :: command, input, output, error
    integer, intent(out) :: status
    call execute_command_line(command//" < "//input//" > "//output//" 2> "//error, exitstat=status)
  end subroutine

  function equal_bytes(a, b) result(same)
    character(len=*), intent(in) :: a, b
    logical :: same
    same = len(a) == len(b) .and. a == b
  end function

  function contains_text(haystack, needle) result(found)
    character(len=*), intent(in) :: haystack, needle
    logical :: found
    integer :: i
    found = .false.
    if (len(needle) == 0 .or. len(needle) > len(haystack)) return
    do i = 1, len(haystack) - len(needle) + 1
      if (haystack(i:i + len(needle) - 1) == needle) then
        found = .true.
        return
      end if
    end do
  end function

  subroutine run_bytes(command, input_bytes, work, tag, status, output_bytes)
    character(len=*), intent(in) :: command, input_bytes, work, tag
    integer, intent(out) :: status
    character(len=:), allocatable, intent(out) :: output_bytes
    call write_bytes(work//"/"//tag//".in", input_bytes)
    call run_capture(command, work//"/"//tag//".in", work//"/"//tag//".out", work//"/"//tag//".err", status)
    output_bytes = read_bytes(work//"/"//tag//".out")
  end subroutine

  function file_exists(path) result(exists)
    character(len=*), intent(in) :: path
    logical :: exists
    inquire(file=path, exist=exists)
  end function

  function line_count(text) result(n)
    character(len=*), intent(in) :: text
    integer :: n, i
    n = 0
    do i = 1, len(text)
      if (text(i:i) == achar(10)) n = n + 1
    end do
    if (len(text) > 0) then
      if (text(len(text):len(text)) /= achar(10)) n = n + 1
    end if
  end function

  function line_at(text, number) result(line)
    character(len=*), intent(in) :: text
    integer, intent(in) :: number
    character(len=:), allocatable :: line
    integer :: i, first, current
    first = 1
    current = 1
    do i = 1, len(text)
      if (text(i:i) == achar(10)) then
        if (current == number) then
          line = text(first:i - 1)
          return
        end if
        current = current + 1
        first = i + 1
      end if
    end do
    if (current == number .and. first <= len(text)) then
      line = text(first:len(text))
    else
      line = ""
    end if
  end function

  function basename(path) result(name)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: name
    integer :: i
    name = path
    do i = len(path), 1, -1
      if (path(i:i) == "/") then
        if (i < len(path)) name = path(i + 1:len(path))
        return
      end if
    end do
  end function

  subroutine fail(message)
    character(len=*), intent(in) :: message
    write(error_unit, "(a)") "FAIL: "//message
    stop 1
  end subroutine

end module
