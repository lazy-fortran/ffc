! Random programs, translated by F1 and by gfortran, must print the same: random_programs FOLDER [SEED [NUMBER]]
! FOLDER has f1 and a2. The starter stands in RUN, the texts behind every program in RUNTIME, the folder of fortseed in FORTSEED.
module random_text
  use, intrinsic :: iso_fortran_env, only: int64
  use tools, only: newline, number_text
  implicit none
  private
  public :: indented, set_seed, statements

  integer(int64), save :: state = 1
  integer, parameter :: width = 40

contains

  subroutine set_seed(seed)
    integer, intent(in) :: seed

    state = modulo(seed*48271_int64 + 11, 2147483647_int64)
    if (state == 0) state = 1
  end subroutine set_seed

  function between(first, last) result(number)                   ! generator of Park and Miller
    integer, intent(in) :: first, last
    integer :: number

    state = mod(state*48271_int64, 2147483647_int64)
    number = first + int(mod(state/8, int(last - first + 1, int64)))
  end function between

  function chance(percent) result(happens)
    integer, intent(in) :: percent
    logical :: happens

    happens = between(1, 100) <= percent
  end function chance

  function one_of(words) result(word)
    character(len=*), intent(in) :: words(:)
    character(len=:), allocatable :: word

    word = trim(words(between(1, size(words))))
  end function one_of

  function letter() result(name)
    character(len=1) :: name

    name = achar(ichar('a') + between(0, 2))
  end function letter

  function relation() result(sign)
    character(len=:), allocatable :: sign

    sign = one_of([character(len=2) :: '==', '/=', '<', '<=', '>', '>='])
  end function relation

  function any_number(first, last) result(text)
    integer, intent(in) :: first, last
    character(len=:), allocatable :: text

    text = number_text(between(first, last))
  end function any_number

  function indented(text) result(moved)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: moved
    integer :: first, length

    moved = ''
    first = 1
    do while (first <= len(text))
      length = index(text(first:), newline)
      moved = moved//'  '//text(first:first + length - 1)
      first = first + length
    end do
  end function indented

  ! Numbers. Every value stays inside 32 bits.

  function small(e) result(text)
    character(len=*), intent(in) :: e
    character(len=:), allocatable :: text

    text = 'mod('//e//', 1000)'
  end function small

  function bounded(e) result(text)
    character(len=*), intent(in) :: e
    character(len=:), allocatable :: text

    text = 'mod('//e//', 100000)'
  end function bounded

  recursive function number(depth) result(e)
    integer, intent(in) :: depth
    character(len=:), allocatable :: e, p, q
    character(len=width), parameter :: names(6) = [character(len=width) :: 'a', 'b', 'c', 'x(3)', 'x(1 + mod(abs1(a), 7))', &
      'f(b, c)']
    integer :: kind

    if (depth == 0) then
      kind = between(1, 7)
      if (kind <= 6) e = trim(names(min(kind, 6)))
      if (kind == 7) e = any_number(0, 99)
      return
    end if
    p = number(depth - 1)
    q = number(depth - 1)
    select case (between(1, 12))
    case (1)
      e = bounded('('//p//' + '//q//')')
    case (2)
      e = bounded('('//p//' - '//q//')')
    case (3)
      e = small(p)//'*'//small(q)
    case (4)
      e = '(-'//small(p)//')'
    case (5)
      e = small(p)//' - (-'//q//')'
    case (6)
      e = '('//p//')/(abs1('//q//') + 1)'
    case (7)
      e = 'mod('//p//', abs1('//q//') + 1)'
    case (8)
      e = 'iand('//p//', '//q//')'
    case (9)
      e = 'ior('//p//', '//q//')'
    case (10)
      e = 'ieor('//p//', '//q//')'
    case (11)
      e = bounded('ishft('//p//', mod('//q//', 33))')
    case default
      e = 'ichar(achar(iand('//p//', 127)))'
    end select
  end function number

  recursive function condition(depth) result(e)
    integer, intent(in) :: depth
    character(len=:), allocatable :: e, p, q

    if (depth == 0) then
      e = bounded(number(1))//' '//relation()
      e = e//' '//bounded(number(1))
      return
    end if
    p = condition(depth - 1)
    q = condition(depth - 1)
    select case (between(1, 4))
    case (1)
      e = p//' .and. '//q
    case (2)
      e = p//' .or. '//q
    case (3)
      e = '('//p//' .or. '//q//')'
    case default
      e = '.not. ('//p//')'
    end select
  end function condition

  ! Statements, each line with its end

  recursive function statements(depth) result(text)
    integer, intent(in) :: depth
    character(len=:), allocatable :: text
    integer :: i
    logical :: with_core

    text = ''
    do i = 1, between(1, 4)
      with_core = chance(40)
      if (with_core) text = text//statement_of_f1(depth)
      if (.not. with_core) text = text//small_statement(depth)
    end do
  end function statements

  recursive function small_statement(depth) result(text)
    integer, intent(in) :: depth
    character(len=:), allocatable :: text, target, i

    select case (between(0, merge(6, 2, depth > 0)))
    case (0, 1)
      target = one_of([character(len=width) :: 'a', 'b', 'c', 'x(2)', 'x(1 + mod(abs1('//letter()//'), 7))'])
      text = target//' = '//bounded(number(2))//newline
    case (2)
      text = 'call s('//one_of([character(len=width) :: 'a', 'x(4)'])
      text = text//', '//bounded(number(1))//', ''text'')'//newline
    case (3, 4)
      text = 'if ('//condition(1)//') then'//newline
      text = text//indented(statements(depth - 1))
      text = text//'else if ('//condition(0)//') then'//newline
      text = text//indented(statements(depth - 1))
      text = text//'else'//newline
      text = text//indented(statements(depth - 1))//'end if'//newline
    case default
      i = 'i'//number_text(depth)
      text = 'do '//i//' = '//any_number(-3, 5)
      text = text//', '//any_number(-1, 7)
      text = text//one_of([character(len=width) :: '', ', 2', ', -1'])//newline
      text = text//'  if ('//condition(0)//') '
      text = text//one_of([character(len=width) :: 'cycle', 'exit'])//newline
      text = text//indented(statements(depth - 1))//'  c = c + '//i//newline//'  c = '//bounded('c')//newline//'end do'//newline
    end select
  end function small_statement

  function characters() result(e)
    character(len=:), allocatable :: e, i, k, place
    character(len=width), parameter :: fixed(12) = [character(len=width) :: 't', 'u', 'e(2)%name', 'e(j)%name', '''x''', &
      '''forty two''', '''''', 'letters(j)', 'constant', 'constant(j:j)', 't(j:7)', 'u(j:j)']
    integer :: kind

    i = any_number(1, 4)
    k = any_number(4, 8)
    place = '1 + mod(abs1('//letter()//'), 7)'
    kind = between(1, 18)
    if (kind <= 12) e = trim(fixed(min(kind, 12)))
    if (kind == 13) e = 't('//i//':'//k//')'
    if (kind == 14) e = 't(j:'//k//')'
    if (kind == 15) e = 't('//i//':j)'
    if (kind == 16) e = 't('//place//':8)'
    if (kind == 17) e = 'u('//place//':'//place//')'
    if (kind == 18) e = 'e('//i//')%name(1:j)'
  end function characters

  recursive function wide(depth) result(e)                       ! numbers of 64 bits
    integer, intent(in) :: depth
    character(len=:), allocatable :: e, p, q

    if (depth == 0) then
      e = one_of([character(len=width) :: 'v', 'w', 'e(j)%weight', 'e(3)%weight', '7_int64', '123456789012_int64', &
        'int('//letter()//', int64)'])
      return
    end if
    p = 'mod('//wide(depth - 1)//', 1000000007_int64)'
    q = 'mod('//wide(depth - 1)//', 1000003_int64)'
    select case (between(1, 10))
    case (1)
      e = '('//p//' + '//q//')'
    case (2)
      e = '('//p//' - '//q//')'
    case (3)
      e = p//'*'//q
    case (4)
      e = p//'/(abs('//q//') + 1)'
    case (5)
      e = 'iand('//p//', '//q//')'
    case (6)
      e = 'ieor('//p//', '//q//')'
    case (7)
      e = 'ishft('//p//', '//any_number(-64, 20)//')'
    case (8)
      e = 'min('//p//', '//q//')'
    case (9)
      e = 'max('//p//', '//q//', v)'
    case default
      e = '('//p//' + mod(a, 100))'
    end select
  end function wide

  recursive function statement_of_f1(depth) result(text)
    integer, intent(in) :: depth
    character(len=:), allocatable :: text

    select case (between(0, merge(10, 7, depth > 0)))
    case (0)
      text = one_of([character(len=width) :: 't', 'u', 'e(j)%name', 'e(4)%name', 'letters(3)', 't(3:6)', 't(j:7)', 'u(j:j)'])
      text = text//' = '//characters()//newline
    case (1)
      text = one_of([character(len=width) :: 'v', 'w', 'e(j)%weight', 'e(1)%weight'])
      text = text//' = '//wide(2)//newline
    case (2)
      text = 'a = '//one_of([character(len=width) :: 'len_trim(', 'index(t, ', 'len('])
      text = text//characters()//')'//newline
      if (chance(25)) text = 'a = size(e)'//newline
    case (3)
      text = 'l = '//characters()//' '//relation()
      text = text//' '//characters()//newline//'if (l) b = b - 1'//newline
    case (4)
      text = 'l = '//wide(1)//' '//relation()
      text = text//' '//wide(1)//' '
      text = text//one_of([character(len=width) :: '.eqv.', '.neqv.', '.and.', '.or.'])//' l'//newline
    case (5)
      text = 'j = 1 + mod(abs1('//letter()//'), 4)'//newline
      text = text//'e(j) = e('//any_number(1, 4)//')'//newline
    case (6)
      text = 'call change(e('//one_of([character(len=width) :: 'j', '2'])//'), '
      text = text//characters()//', '
      text = text//wide(1)//')'//newline
    case (7)
      text = 'call grow(more, j)'//newline//'b = '//bounded('b')//' + more(1 + mod(abs1(c), size(more)))'//newline
    case (8)
      text = 'select case (mod('//letter()//', 10))'//newline//'case (-3, 4)'//newline
      text = text//indented(statements(depth - 1))//'case (0, 6, 7, 8)'//newline
      text = text//indented(statements(depth - 1))//'case default'//newline
      text = text//indented(statements(depth - 1))//'end select'//newline
    case (9)                                                     ! one character needs other cases
      text = 'select case ('//one_of([character(len=width) :: 't', 'u', 'e(j)%name', 't(2:j + 1)', 'constant'])//')'//newline
      text = text//'case (''x'', ''forty two'')'//newline
      text = text//indented(statements(depth - 1))//'case ('''')'//newline
      text = text//indented(statements(depth - 1))//'end select'//newline
    case default
      text = 'if ('//characters()//' '//relation()
      text = text//' '//characters()//') then'//newline
      text = text//indented(statements(depth - 1))//'end if'//newline
    end select
  end function statement_of_f1
end module random_text

program random_programs
  use random_text, only: set_seed, statements, indented
  use tools, only: argument, begin, build, fail, finish, newline, number_text, output_of, read_file, run, variable, work, write_file
  implicit none
  character(len=:), allocatable :: starter
  integer :: first, number, seed, compared

  call begin()
  starter = variable('RUN', '')//' '
  first = 1
  number = 5
  if (command_argument_count() > 1) first = number_of(argument(2))
  if (command_argument_count() > 2) number = number_of(argument(3))
  compared = 0
  do seed = first, first + number - 1
    call compare()
  end do
  if (compared == 0) call fail('no program was valid')
  write (*, '(a)') 'F1: '//number_text(compared)//' of '//number_text(number)// &
    ' random programs valid, all as with gfortran'
  call finish()

contains

  function number_of(text) result(number)
    character(len=*), intent(in) :: text
    integer :: number

    read (text, *) number
  end function number_of

  subroutine compare()
    character(len=:), allocatable :: source, output, expected
    integer :: status

    source = work//'/p'//number_text(seed)//'.f90'
    call write_file(source, random_program())
    output = output_of('cd '//work//' && gfortran -O0 -w -fsanitize=undefined -fno-sanitize-recover -fcheck=all -o host '// &
      source// &
      ' "$FORTSEED/tests/bytes.f90" 2>&1', status)
    if (status /= 0) call fail('gfortran does not translate seed '//number_text(seed), output)
    expected = output_of(work//'/host 2> /dev/null', status)
    if (status /= 0) return                                      ! a result outside of 32 bits: not valid
    compared = compared + 1
    output = output_of('exec 2>&1; '//starter//build//'/f1 < '//source//' > '//work// &
      '/text && cat $RUNTIME >> '// &
      work//'/text && '//starter//build//'/a2 < '//work//'/text > '//work//'/program && timeout 20 '//starter//work//'/program', &
        status)
    if (status == 0 .and. output == expected .and. len(output) == len(expected)) return
    call run('cp '//source//' '//build)
    call fail('seed '//number_text(seed)//', '//build//'/p'//number_text(seed)//'.f90', output)
  end subroutine compare

  function random_program() result(text)
    character(len=:), allocatable :: text
    integer :: i

    text = part('f1_start')//part('start')//part('f1_variables')//part('values')
    do i = 1, 12
      text = text//broken(indented(statements(2)))//part('show')//part('f1_show')
    end do
    text = text//part('procedures')//part('f1_procedures')//'end program p'//newline
  end function random_program

  ! The lines of random_parts.txt behind = NAME
  function part(name) result(text)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: text
    character(len=:), allocatable, save :: parts
    integer :: first, length

    if (.not. allocated(parts)) parts = newline//read_file('test/random/random_parts.txt')//'= '
    first = index(parts, newline//'= '//name//newline) + len(name) + 4
    length = index(parts(first:), newline//'= ')
    text = parts(first:first + length - 1)
  end function part

  function broken(text) result(changed)                          ! gfortran reads 132 columns
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: changed, line
    integer :: first, cut, length

    changed = ''
    first = 1
    do while (first <= len(text))
      length = index(text(first:), newline)
      line = text(first:first + length - 2)
      do while (len(line) > 110)
        cut = index(line(:110), ' ', back=.true.)
        changed = changed//line(:cut)//'&'//newline
        line = '    '//line(cut:)
      end do
      changed = changed//line//newline
      first = first + length
    end do
  end function broken
end program random_programs
