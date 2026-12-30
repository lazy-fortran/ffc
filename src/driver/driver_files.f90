! Files as texts, lists of texts, and commands of the shell
module driver_files
  use, intrinsic :: iso_fortran_env, only: int64, error_unit
  implicit none
  private
  public :: text, append, has, read_file, write_file, file_exists, folder_of, base_of, ending_of, quoted, run, stop_with, stop_at, &
            next_line, number_text, lower

  type :: text
    character(len=:), allocatable :: s
  end type text

contains

  subroutine append(list, s)
    type(text), allocatable, intent(inout) :: list(:)
    character(len=*), intent(in) :: s
    type(text), allocatable :: larger(:)
    integer :: i, n
    n = 0
    if (allocated(list)) n = size(list)
    allocate (larger(n + 1))
    do i = 1, n
      call move_alloc(list(i)%s, larger(i)%s)
    end do
    larger(n + 1)%s = s
    call move_alloc(larger, list)
  end subroutine append

  function has(list, s) result(answer)
    type(text), intent(in) :: list(:)
    character(len=*), intent(in) :: s
    logical :: answer
    integer :: i
    answer = .true.
    do i = 1, size(list)
      if (list(i)%s == s .and. len(list(i)%s) == len(s)) return
    end do
    answer = .false.
  end function has

  subroutine read_file(name, content, is_there)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: content
    logical, intent(out) :: is_there
    integer :: unit, status
    integer(int64) :: bytes
    is_there = .false.
    open (newunit=unit, file=name, access='stream', form='unformatted', status='old', action='read', iostat=status)
    if (status /= 0) return
    inquire (unit=unit, size=bytes)
    if (bytes < 0) bytes = 0
    allocate (character(len=bytes) :: content)
    if (bytes > 0) read (unit, iostat=status) content
    close (unit)
    is_there = status == 0
  end subroutine read_file

  subroutine write_file(name, content)
    character(len=*), intent(in) :: name, content
    integer :: unit, status
    open (newunit=unit, file=name, access='stream', form='unformatted', status='replace', action='write', iostat=status)
    if (status /= 0) call stop_with('cannot write '//name)
    write (unit, iostat=status) content
    if (status /= 0) call stop_with('cannot write '//name)
    close (unit)
  end subroutine write_file

  function file_exists(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    inquire (file=name, exist=answer)
  end function file_exists

  function folder_of(name) result(folder)            ! with / at the end, or nothing
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: folder
    folder = name(:index(name, '/', back=.true.))
  end function folder_of

  function base_of(name) result(base)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: base
    base = name(index(name, '/', back=.true.) + 1:)
  end function base_of

  function ending_of(name) result(ending)            ! f90 of a/b.f90
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: ending
    integer :: at
    ending = base_of(name)
    at = index(ending, '.', back=.true.)
    if (at == 0) at = len(ending)
    ending = ending(at + 1:)
  end function ending_of

  function quoted(s) result(q)                       ! one word for the shell
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: q
    integer :: i
    q = "'"
    do i = 1, len(s)
      if (s(i:i) == "'") then
        q = q//"'\''"
      else
        q = q//s(i:i)
      end if
    end do
    q = q//"'"
  end function quoted

  subroutine run(command, status)
    character(len=*), intent(in) :: command
    integer, intent(out) :: status
    integer :: started
    status = 0
    call execute_command_line(command, exitstat=status, cmdstat=started)
    if (started /= 0) status = 127
  end subroutine run

  subroutine stop_with(message)
    character(len=*), intent(in) :: message
    write (error_unit, '(a)') 'ffc: '//message
    stop 1, quiet=.true.
  end subroutine stop_with

  subroutine stop_at(name, line, message)            ! as the compiler says what is wrong in a file
    character(len=*), intent(in) :: name, message
    integer, intent(in) :: line
    write (error_unit, '(a)') name//':'//number_text(line)//':1: error: '//message
    stop 1, quiet=.true.
  end subroutine stop_at

  ! The line that begins at place at, without its end. at becomes the start of the next one, or 0 behind the last one
  subroutine next_line(content, at, first, last)
    character(len=*), intent(in) :: content
    integer, intent(inout) :: at
    integer, intent(out) :: first, last
    integer :: length
    first = at
    length = index(content(first:), new_line('a'))
    if (length == 0) then
      last = len(content)
      at = 0
    else
      last = first + length - 2
      at = first + length
      if (at > len(content)) at = 0
    end if
  end subroutine next_line

  function number_text(n) result(s)
    integer, intent(in) :: n
    character(len=:), allocatable :: s
    character(len=12) :: digits
    write (digits, '(i0)') n
    s = trim(digits)
  end function number_text

  function lower(s) result(l)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: l
    integer :: i
    l = s
    do i = 1, len(s)
      if (s(i:i) >= 'A' .and. s(i:i) <= 'Z') l(i:i) = achar(iachar(s(i:i)) + 32)
    end do
  end function lower

end module driver_files
