!> The source of a whole program from its object files and archives, for mistakes that no single file shows
module whole_program
  use driver_files, only: text, next_line, lower
  use driver_words, only: word_set, add_word, add_words, has_word
  implicit none
  private
  public :: add_units, add_unit, write_program, own_modules

  character(len=*), parameter :: end_of_line = new_line('a')
  character(len=*), parameter :: own_modules(*) = [character(len=16) :: 'iso_fortran_env', 'iso_c_binding', 'ieee_arithmetic', &
    'ieee_exceptions', 'ieee_features', 'omp_lib', 'omp_lib_kinds', 'openacc']

  type :: unit_record                                ! a file of the program
    character(len=:), allocatable :: name, facts, source
    logical :: is_wanted = .false.                   ! named itself, not only in an archive
    logical :: is_taken = .false.
    logical :: is_complete = .false., is_incomplete = .false.   ! known answers of all_there
  end type unit_record
  type(unit_record), allocatable :: units(:)
  type(word_set) :: taken_words, taken_procedures    ! of the files in the program

contains

  subroutine add_units(found, is_wanted)
    type(text), intent(in) :: found(:)
    logical, intent(in) :: is_wanted
    integer :: i, at, start, fact_bytes, source_bytes, behind
    character(len=:), allocatable :: line
    do i = 1, size(found)
      at = 1
      do while (at + 4 < len(found(i)%s))
        if (iachar(found(i)%s(at:at)) == 0) then     ! between the parts that the linker has joined
          at = at + 1
          cycle
        end if
        start = at + index(found(i)%s(at:), end_of_line)
        line = found(i)%s(at:start - 2)
        read (line, *) fact_bytes, source_bytes
        behind = index(line, ' ')
        behind = behind + index(line(behind + 1:), ' ')
        call add_unit(line(behind + 1:), found(i)%s(start:start + fact_bytes - 1), &
                      found(i)%s(start + fact_bytes:start + fact_bytes + source_bytes - 1), is_wanted)
        at = start + fact_bytes + source_bytes
      end do
    end do
  end subroutine add_units

  subroutine add_unit(name, facts, source, is_wanted)
    character(len=*), intent(in) :: name, facts, source
    logical, intent(in) :: is_wanted
    type(unit_record), allocatable :: larger(:)
    integer :: i, n
    if (.not. allocated(units)) allocate (units(0))
    n = size(units)
    do i = 1, n                                      ! an archive can be named twice
      if (len(units(i)%source) /= len(source)) cycle
      if (units(i)%source /= source) cycle
      units(i)%is_wanted = units(i)%is_wanted .or. is_wanted
      return
    end do
    allocate (larger(n + 1))
    do i = 1, n
      call move_alloc(units(i)%name, larger(i)%name)
      call move_alloc(units(i)%facts, larger(i)%facts)
      call move_alloc(units(i)%source, larger(i)%source)
      larger(i)%is_wanted = units(i)%is_wanted
    end do
    larger(n + 1)%name = name
    larger(n + 1)%facts = facts
    larger(n + 1)%source = source
    larger(n + 1)%is_wanted = is_wanted
    call move_alloc(larger, units)
  end subroutine add_unit

  ! The files of the program, each behind the modules it uses. From archives come the modules in use with their submodules, and the
  ! files with procedures outside of modules or with names of C that are wanted
  subroutine write_program(name)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: facts
    integer :: i, unit
    logical :: has_more
    open (newunit=unit, file=name, access='stream', form='unformatted', status='replace', action='write')
    facts = ''
    do i = 1, size(units)
      if (units(i)%is_wanted) call take(i, unit, facts)
    end do
    if (.not. any(units%is_wanted)) then
      do i = 1, size(units)
        call take(i, unit, facts)
      end do
    end if
    has_more = .true.
    do while (has_more)
      has_more = .false.
      do i = 1, size(units)
        if (units(i)%is_taken) cycle
        if (.not. completes(units(i)%facts, facts)) then
          if (.not. binds_wanted(units(i)%facts, facts) .and. .not. is_called(i)) cycle
          if (.not. all_there(i)) cycle
        end if
        call take(i, unit, facts)
        has_more = .true.
      end do
    end do
    close (unit)
  end subroutine write_program

  function is_called(i) result(answer)               ! an external procedure whose name stands in the program, which has none yet
    integer, intent(in) :: i
    logical :: answer
    integer :: at, first, last
    answer = .false.
    if (index(end_of_line//units(i)%facts, end_of_line//'procedure ') == 0) return
    if (index(end_of_line//units(i)%facts, end_of_line//'program ') > 0) return
    at = 1
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      if (index(units(i)%facts(first:last), 'procedure ') /= 1) cycle
      if (has_word(taken_procedures, units(i)%facts(first + 10:last))) then
        answer = .false.
        return
      end if
      if (.not. answer) answer = has_word(taken_words, units(i)%facts(first + 10:last))
    end do
  end function is_called

  function completes(own, facts) result(answer)      ! a submodule of a module in the program
    character(len=*), intent(in) :: own, facts
    logical :: answer
    integer :: at, first, last, space
    answer = .false.
    if (len(own) == 0) return
    at = 1
    do while (at > 0)
      call next_line(own, at, first, last)
      if (index(own(first:last), 'submodule ') /= 1) cycle
      space = index(own(first + 10:last), ' ')
      answer = index(end_of_line//facts, end_of_line//'module '//own(first + 10:first + 8 + space)//end_of_line) > 0
      if (answer) return
    end do
  end function completes

  function binds_wanted(own, facts) result(answer)   ! a procedure with a name of C that the program calls and does not have
    character(len=*), intent(in) :: own, facts
    logical :: answer
    integer :: at, first, last
    answer = .false.
    if (index(end_of_line//own, end_of_line//'binds ') == 0) return
    at = 1
    do while (at > 0)
      call next_line(own, at, first, last)
      if (index(own(first:last), 'binds ') /= 1) cycle
      answer = index(end_of_line//facts, end_of_line//'wants '//own(first + 6:last)//end_of_line) > 0 .and. &
               index(end_of_line//facts, end_of_line//own(first:last)//end_of_line) == 0
      if (answer) return
    end do
  end function binds_wanted

  function provider(name, from) result(i)            ! the file with a module, 0: none
    character(len=*), intent(in) :: name
    integer, intent(in) :: from                      ! file that uses it
    integer :: i
    if (index(end_of_line//units(from)%facts, end_of_line//'module '//name//end_of_line) > 0) then
      i = from
      return
    end if
    do i = 1, size(units)
      if (index(end_of_line//units(i)%facts, end_of_line//'module '//name//end_of_line) > 0) return
    end do
    i = 0
  end function provider

  recursive function all_there(i) result(answer)     ! the modules a file uses
    integer, intent(in) :: i
    logical :: answer
    integer :: at, first, last, from
    answer = .true.
    if (units(i)%is_taken .or. units(i)%is_complete) return
    answer = .false.
    if (units(i)%is_incomplete) return
    units(i)%is_incomplete = .true.
    at = 1
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      if (index(units(i)%facts(first:last), 'use ') /= 1) cycle
      if (any(own_modules == units(i)%facts(first + 4:last))) cycle
      from = provider(units(i)%facts(first + 4:last), i)
      if (from == 0) return
      if (from == i) cycle
      if (.not. all_there(from)) return
    end do
    units(i)%is_complete = .true.
    units(i)%is_incomplete = .false.
    answer = .true.
  end function all_there

  recursive subroutine take(i, unit, facts)
    integer, intent(in) :: i, unit
    character(len=:), allocatable, intent(inout) :: facts
    character(len=:), allocatable :: line, name
    integer :: at, first, last, from, k, space
    if (units(i)%is_taken) return
    units(i)%is_taken = .true.
    call add_words(taken_words, lower(units(i)%source))
    at = 1
    if (len(units(i)%facts) == 0) return
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      line = units(i)%facts(first:last)
      if (index(line, 'procedure ') == 1) call add_word(taken_procedures, line(11:))
      if (index(line, 'use ') == 1) then
        from = provider(line(5:), i)
        if (from > 0) call take(from, unit, facts)
      else if (index(line, 'submodule ') == 1) then
        line = line(11:)
        space = index(line, ' ')
        name = line(:space - 1)
        from = provider(name, i)
        if (from > 0) call take(from, unit, facts)
        line = line(space + 1:)
        line = line(:index(line, ' ') - 1)
        if (line == name) cycle
        do k = 1, size(units)                        ! its parent
          if (index(end_of_line//units(k)%facts, end_of_line//'submodule '//name//' ') == 0) cycle
          if (index(units(k)%facts, ' '//line//end_of_line) > 0) call take(k, unit, facts)
        end do
      end if
    end do
    facts = facts//units(i)%facts
    write (unit) units(i)%source
  end subroutine take

end module whole_program
