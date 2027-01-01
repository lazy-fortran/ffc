!> What the tests of ffc share: the compilers from the seed, shell commands in a folder of their own, and work divided among processes.
module test_tools
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  private
  public :: begin, begin_parts, build_hosts, program_of, step, status_of, content, save_text, first_line, first_difference, &
    was_right, note_right, is_there, is_mine, fail, number_text
  character(len=:), allocatable, public, protected :: work     ! of this process, empty at the start
  integer, public, protected :: part = 0                       ! 0 in the process that starts the others
  integer :: parts = 1
  character(len=*), parameter, public :: newline = new_line('a')

contains

  !> Builds the chain from the seed if it has changed, and an empty folder for the test. In all commands $build and $chain are the folders
  !> with the programs of ffc and of fortseed, $library_source and $start texts, $fortseed, $fortfront, $fortrt and $fortback the
  !> dependencies, and $work the folder. $run starts a program, $stored_library is the runtime library, and text writes files for the translator
  subroutine begin(test, only_for_x86_64)
    character(len=*), intent(in) :: test
    logical, intent(in), optional :: only_for_x86_64
    character(len=20) :: argument
    integer :: status
    call execute_command_line('test "$(uname -s -m)" = "Linux x86_64"', exitstat=status)
    if (status /= 0 .and. present(only_for_x86_64)) then
      print '(a)', test//': NOT run, needs Linux on x86-64'
      stop 77, quiet=.true.                          ! skipped
    end if
    call execute_command_line('case $(uname -s -m) in "Linux x86_64" | "Darwin arm64") ;; *) exit 1 ;; esac', exitstat=status)
    if (status /= 0) then
      print '(a)', test//': NOT run, needs Linux on x86-64 or macOS on ARM64'
      stop 77, quiet=.true.                          ! skipped
    end if
    call get_command_argument(1, argument)
    if (argument /= '') read (argument, *) part
    call get_command_argument(2, argument)
    if (argument /= '') read (argument, *) parts
    work = 'build/compiler/tests/'//test//'/'//number_text(part)
    if (part == 0) then
      call shell('sh bootstrap.sh quick')
      call shell('rm -rf build/compiler/tests/'//test)
    end if
    call shell('mkdir -p '//work)
  end subroutine begin

  !> The compilers $build/host-NAME, by gfortran and with all checks. Tests that start together build each one once
  subroutine build_hosts(names)
    character(len=*), intent(in) :: names            ! blanks between them
    call step(names//' by gfortran', 'all=; for name in '//names//'; do ( host=$build/host-$name; exec 9> $host.lock; '// &
              '! command -v flock > /dev/null || flock 9; '// &
              'state=$(cat $build/$name.f90 | cksum); '// &
              'test -x $host && test "$(cat $host.state)" = "$state" && exit; mkdir -p $host-files; '// &
              'gfortran -std=f2018 -Wall -Werror -O1 -g -fcheck=all -fsanitize=undefined -fno-sanitize-recover '// &
              '-J $host-files -o $host $build/$name.f90 $fortseed/tests/bytes.f90 && echo "$state" > $host.state ) & '// &
              'all="$all $!"; done; for job in $all; do wait $job || exit 1; done')
  end subroutine build_hosts

  !> A program of app/, which fo builds beside the tests, fpm in the folder app
  function program_of(name) result(path)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: path
    character(len=1000) :: own
    call get_command_argument(0, own)
    path = own(:index(own, '/', back=.true.))
    if (.not. is_there(path//name)) path = path//'../app/'
    path = path//name
    if (.not. is_there(path)) call fail('no program '//name//', first build all with fo or fpm')
  end function program_of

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
    call execute_command_line('. ./build/compiler/places; library_source=$build/library_source.f90; '// &
                              'start=$build/start.a2; work='//work//'; '//command, exitstat=status, cmdstat=problem)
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

  !> Whether the test was right when FILES, which has all that it runs, had the same content. It then needs no second run
  function was_right(name, files) result(answer)
    character(len=*), intent(in) :: name, files
    logical :: answer
    answer = status_of('{ cat '//files//' && gfortran --version; } > $work/judged && cksum < $work/judged > $work/sum && '// &
                       'cmp -s $work/sum build/right/'//name) == 0
  end function was_right

  subroutine note_right(name)                        ! after was_right with the same name
    character(len=*), intent(in) :: name
    call step('mark', 'mkdir -p build/right/'//name(:index(name, '/'))//' && cp $work/sum build/right/'//name)
  end subroutine note_right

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
