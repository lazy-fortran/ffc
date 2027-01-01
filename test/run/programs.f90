!> The program collection of FortFront. Counts the programs that print the same and end with the same status as when gfortran translates
!> them, and shows why ffc rejects the others. A program that ffc translates to something wrong is a failure, unless it is in UNDEFINED.
!> The results of gfortran are kept in build/gfortran, and beside them the checksum of a program that was right, which does not run
!> again. All verdicts are in build/compiler/tests/programs/verdicts.
program test_programs
  use test_tools
  implicit none
  character(len=*), parameter :: tab = achar(9), start = '--- program: '
  character(len=*), parameter :: undefined(9) = [character(len=48) :: &  ! the standard leaves the result open
    'real_numbers: if inside do loop', &             ! prints a random number
    'real_numbers: intrinsics timing', &             ! prints times
    'arrays: control flow associate construct', &    ! prints variables without a value
    'statements: undefined var segfault', &          ! the same
    'formats: reject namelist 01 14', &              ! the same
    'statements: if condition identifiers', &        ! compares variables without a value
    'pointers: pointer assignment if', &             ! asks for the state of a pointer without one
    'formats: e descriptor 3', &                     ! digits of the exponent for a width of 0, gfortran 14 and 16 differ
    'formats: io implied do print 5']                ! a format without a descriptor for the value: what is printed before the error
  character(len=*), parameter :: inexact = 'arrays: array elemental intrinsic print 2'      ! tan(4): below one unit, not below half of one
  character(len=*), parameter :: inexact_on_macos = 'real_numbers: libm extra'             ! the last digit of atan in its C library
  character(len=*), parameter :: too_large(2) = [character(len=48) :: &
    'texts: huge intrinsic 2', &                     ! prints 2 GB
    'allocatable: integer character width']          ! a text of 4 GB, more memory than a CI machine has
  character(len=:), allocatable :: files, path, area, text, name
  integer :: number, place, verdicts
  call begin('programs')
  if (part == 0) then
    call build_hosts('fortran_to_a2')
    call step('list of the collection', 'ls $fortfront/test/programs/*.txt > $work/names; mkdir -p build/gfortran')
    call begin_parts()
    call show_verdicts()
    stop
  end if
  open (newunit=verdicts, file=work//'/verdicts', status='replace', action='write')
  files = content('build/compiler/tests/programs/0/names')
  number = 0
  do while (len(files) > 0)
    path = first_line(files)
    area = path(index(path, '/', back=.true.) + 1:len(path) - 4)
    text = content(path)
    place = index(text, start)
    do while (place > 0)
      text = text(place + len(start):)
      name = area//': '//first_line(text)
      place = index(text, start)
      if (any(too_large == name)) cycle
      number = number + 1
      if (is_mine(number)) call judge(number, name, text(:merge(place - 1, len(text), place > 0)))
    end do
  end do
  close (verdicts)

contains

  subroutine judge(number, name, source)
    integer, intent(in) :: number
    character(len=*), intent(in) :: name, source
    character(len=:), allocatable :: folder, why
    integer :: status, wanted
    folder = 'build/gfortran/'//number_text(number)
    call find_wanted(folder, source, wanted)
    if (wanted == -1) then
      call decide('not by gfortran', name, '')
      return
    end if
    call save_text(work//'/in.f90', source//newline)
    status = status_of('text $work/in.f90 $stored_library | '// &
                       'timeout 20 $build/host-fortran_to_a2 > $work/ours.a2 2> $work/messages')
    if (status /= 0) then
      why = content(work//'/messages')
      why = first_line(why)
      if (why == '') why = 'no message'
      call decide('rejected', name, without_place(why))
      return
    end if
    if (status_of('test "$(cksum < $work/ours.a2)" = "$(cat '//folder//'/right 2> /dev/null)"') == 0) then
      call decide('right', name, '')                 ! the same program as when it was right
      return
    end if
    call step('mark', 'rm -f '//folder//'/right')
    if (status_of('cat $start $work/ours.a2 | timeout 20 $run $chain/a2 > $work/program 2> $work/messages') /= 0) then
      why = content(work//'/messages')
      call decide('rejected', name, 'a2: '//first_line(why))
      return
    end if
    status = status_of('rm -rf $work/files && mkdir $work/files && cd $work/files && '// &
                       'timeout 20 $run ../program < /dev/null > ../got 2> ../got.messages')
    why = first_difference(work//'/got', folder//'/output')
    if (why == '' .and. status /= wanted) why = 'status '//number_text(status)//' instead of '//number_text(wanted)
    if (why == '') call step('mark', 'cksum < $work/ours.a2 > '//folder//'/right')
    call decide(trim(merge('right', 'wrong', why == '')), name, why)
  end subroutine judge

  subroutine decide(kind, name, why)
    character(len=*), intent(in) :: kind, name, why
    write (verdicts, '(a)') kind//tab//name//tab//why
  end subroutine decide

  !> What gfortran makes of it, -1 if it rejects the program
  subroutine find_wanted(folder, source, wanted)
    character(len=*), intent(in) :: folder, source
    integer, intent(out) :: wanted
    character(len=:), allocatable :: text
    if (is_there(folder//'/status')) then
      text = content(folder//'/a.f90')
      if (len(text) == len(source) .and. text == source) then
        text = content(folder//'/status')
        read (text, *) wanted
        return
      end if
    end if
    call step('folder', 'rm -rf '//folder//' && mkdir -p '//folder)
    call save_text(folder//'/a.f90', source)
    wanted = -1
    if (status_of('cd '//folder//' && timeout 20 gfortran -w -std=gnu -fcoarray=single -o a a.f90 > /dev/null 2>&1') == 0) &
      wanted = status_of('cd '//folder//' && timeout 20 ./a < /dev/null > output 2> messages')
    call step('gfortran''s program', 'rm -f '//folder//'/a')
    call save_text(folder//'/status', number_text(wanted))
  end subroutine find_wanted

  subroutine show_verdicts()
    character(len=:), allocatable :: verdicts, line, kind, name, wrong
    integer :: count
    logical :: is_macos
    is_macos = status_of('test $(uname -s) = Darwin') == 0
    call step('verdicts', 'all=build/compiler/tests/programs/verdicts; '// &
      'cat build/compiler/tests/programs/[1-9]*/verdicts | sort > $all; '// &
      'awk -F ''\t'' ''{ sub(/:.*/, "", $2); n[$2, $1]++; n["all", $1]++; areas[$2]; kinds[$1] } '// &
      'END { areas["all"]; for (a in areas) { line = sprintf("%-22s", a); '// &
      'for (k in kinds) if ((a, k) in n) line = line sprintf(" %s %4d", k, n[a, k]); print line } }'' $all | sort; '// &
      'grep "^rejected" $all | cut -f 3 | sed "s/^[^:]*: //" | sort | uniq -c | sort -rn | head -25')
    verdicts = content('build/compiler/tests/programs/verdicts')
    count = 0
    wrong = ''
    do while (len(verdicts) > 0)
      line = first_line(verdicts)
      kind = line(:index(line, tab) - 1)
      line = line(len(kind) + 2:)
      name = line(:index(line, tab) - 1)
      if (kind == 'right') count = count + 1
      if (name == inexact .or. is_macos .and. name == inexact_on_macos) cycle
      if (kind == 'wrong' .and. .not. any(undefined == name)) wrong = wrong//newline//line
    end do
    if (wrong /= '' .or. count == 0) call fail('programs:'//wrong)
  end subroutine show_verdicts

  !> Without the file and line in front
  pure function without_place(message) result(text)
    character(len=*), intent(in) :: message
    character(len=:), allocatable :: text
    integer :: place
    text = message
    place = index(message, ': ')
    if (place < 2) return
    if (scan(message(place - 1:place - 1), '0123456789') == 1 .and. index(message(:place), ' ') == 0) text = message(place + 2:)
  end function without_place

end program test_programs
