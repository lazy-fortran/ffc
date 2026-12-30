!> What the tests of ffc share: the places of the compilers, shell commands in a folder of their own, and work divided among processes.
!> `make` builds the compilers from the seed and writes their places to build/compiler/places
module test_tools
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  private
  public :: begin, begin_parts, step, status_of, content, save_text, first_line, first_difference, is_there, is_mine, &
    fail, number_text
  character(len=:), allocatable, public, protected :: work     ! of this process, empty at the start
  integer, public, protected :: part = 0                       ! 0 in the process that starts the others
  integer :: parts = 1
  character(len=*), parameter :: places = 'build/compiler/places', newline = new_line('a')

contains

  !> A folder for the test, empty. In all commands $build, $chain, $seed, $fortrt, $collection, $top and $work are the places
  subroutine begin(test)
    character(len=*), intent(in) :: test
    character(len=20) :: argument
    if (.not. is_there(places)) call fail(test//': first build the compilers with make, on Linux x86-64')
    call get_command_argument(1, argument)
    if (argument /= '') read (argument, *) part
    call get_command_argument(2, argument)
    if (argument /= '') read (argument, *) parts
    work = 'build/compiler/tests/'//test//'/'//number_text(part)
    if (part == 0) call shell('rm -rf build/compiler/tests/'//test)
    call shell('mkdir -p '//work)
  end subroutine begin

  !> The same program once for each processor, each with its part of the work. It fails if one of them does
  subroutine begin_parts()
    character(len=1000) :: program
    call get_command_argument(0, program)
    if (status_of('n=$(getconf _NPROCESSORS_ONLN); all=; for i in $(seq $n); do '//trim(program)// &
        ' $i $n & all="$all $!"; done; bad=0; for i in $all; do wait $i || bad=1; done; exit $bad') /= 0) stop 1
  end subroutine begin_parts

  pure function is_mine(number) result(answer)
    integer, intent(in) :: number
    logical :: answer
    answer = modulo(number, parts) + 1 == part
  end function is_mine

  function status_of(command) result(status)
    character(len=*), intent(in) :: command
    integer :: status, problem
    call execute_command_line('. ./'//places//'; work='//work//'; '//command, exitstat=status, cmdstat=problem)
    if (problem < 0) call fail('no shell: '//command)  ! above 0: status 126 or 127, which a program may have too
  end function status_of

  !> A command that has to succeed. What it writes to standard error is shown if not
  subroutine step(name, command)
    character(len=*), intent(in) :: name, command
    integer :: status
    status = status_of('{ '//command//newline//'} 2> $work/messages')
    if (status /= 0) call fail(name//': status '//number_text(status)//newline//content(work//'/messages'))
  end subroutine step

  subroutine shell(command)
    character(len=*), intent(in) :: command
    integer :: status
    call execute_command_line(command, exitstat=status)
    if (status /= 0) call fail(command)
  end subroutine shell

  function content(path) result(text)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: text
    integer :: unit, bytes, status
    open (newunit=unit, file=path, access='stream', form='unformatted', status='old', action='read', iostat=status)
    if (status /= 0) call fail('cannot open '//path)
    inquire (unit=unit, size=bytes)
    allocate (character(len=bytes) :: text)
    if (bytes > 0) read (unit) text
    close (unit)
  end function content

  subroutine save_text(path, text)
    character(len=*), intent(in) :: path, text
    integer :: unit, status
    open (newunit=unit, file=path, access='stream', form='unformatted', status='replace', action='write', iostat=status)
    if (status /= 0) call fail('cannot write '//path)
    write (unit) text
    close (unit)
  end subroutine save_text

  !> Takes the first line away from the text
  function first_line(text) result(line)
    character(len=:), allocatable, intent(inout) :: text
    character(len=:), allocatable :: line
    integer :: place
    place = index(text, newline)
    if (place == 0) place = len(text) + 1
    line = text(:place - 1)
    text = text(min(place, len(text)) + 1:)
  end function first_line

  !> The first line in which two files differ, empty if they are equal
  function first_difference(ours, wanted) result(message)
    character(len=*), intent(in) :: ours, wanted
    character(len=:), allocatable :: message, a, b, line_a, line_b
    integer :: number
    a = content(ours)
    b = content(wanted)
    message = ''
    if (len(a) == len(b) .and. a == b) return
    number = 0
    do
      number = number + 1
      line_a = first_line(a)
      line_b = first_line(b)
      if (len(line_a) /= len(line_b) .or. line_a /= line_b) exit
      if (len(a) == 0 .and. len(b) == 0) exit          ! only the end of the last line
    end do
    message = 'line '//number_text(number)//': "'//line_a(:min(200, len(line_a)))//'" instead of "'// &
      line_b(:min(200, len(line_b)))//'"'
  end function first_difference

  function is_there(path) result(answer)
    character(len=*), intent(in) :: path
    logical :: answer
    inquire (file=path, exist=answer)
  end function is_there

  pure function number_text(number) result(text)
    integer, intent(in) :: number
    character(len=:), allocatable :: text
    character(len=12) :: digits
    write (digits, '(i0)') number
    text = trim(digits)
  end function number_text

  subroutine fail(message)
    character(len=*), intent(in) :: message
    write (error_unit, '(a)') 'FAIL: '//message
    stop 1
  end subroutine fail

end module test_tools
