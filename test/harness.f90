module test_harness
  use iso_fortran_env, only: error_unit
  implicit none
  private
  public :: argument, read_bytes, write_bytes, run_capture, equal_bytes, contains_text, fail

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

  subroutine fail(message)
    character(len=*), intent(in) :: message
    write(error_unit, "(a)") "FAIL: "//message
    stop 1
  end subroutine

end module
