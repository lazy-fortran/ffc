! The interfaces of the runtime library in parts, so that a file is translated only with the modules whose names it has. Such a library
! has for each module the lines
!   + NAME BYTES NAMES             BYTES of its text and of the list of its procedures
!   u NAME                         a module that it uses
!   w WORD                         a program with this word needs it
! and then the text and the list. Behind the line = stand the names of its data. The list is for fortran_to_a2, see stored_library.f90:
! names of modules that are left out. If it needs one of them it stops, and has to get the whole library.
module library_parts
  use driver_files, only: next_line, number_text, lower
  use driver_words, only: word_set, add_words, has_word
  implicit none
  private
  public :: divide_library, choose_library

  character(len=*), parameter :: end_of_line = new_line('a')

contains

  function divide_library(library) result(parts)     ! library: the output of store_library
    character(len=*), intent(in) :: library
    character(len=:), allocatable :: parts, name, head, list
    integer :: at, first, last, begin
    logical :: is_public
    parts = ''
    begin = 0
    is_public = .false.
    at = 1
    do while (at > 0)
      call next_line(library, at, first, last)
      associate (line => library(first:last))
        if (index(line, achar(0)) > 0) exit
        if (begin == 0) then
          if (index(line, 'module ') /= 1) cycle
          begin = first
          name = line(8:)
          head = 'w '//name//end_of_line
          if (index(name, 'omp_lib') > 0 .or. index(name, 'openacc') > 0) head = 'w '//name(index(name, 'rt_') + 3:)//end_of_line
          if (index(name, 'ieee') > 0) head = head//'w ieee_arithmetic'//end_of_line//'w ieee_exceptions'//end_of_line
          list = ''
        else if (line == 'end module '//name) then
          parts = parts//'+ '//name//' '//number_text(last + 2 - begin)//' '//number_text(len(list))//end_of_line//head// &
                  library(begin:last + 1)//list
          begin = 0
        else if (index(line, 'use ') == 1 .and. index(line, 'rt_') > 0) then
          head = head//'u '//line(5:scan(line//',', ',') - 1)//end_of_line
        else if (index(line, 'module ') == 1) then
          call add_procedure(line)
        end if
        if (index(line, 'public ::') == 1) is_public = .true.
        if (is_public) call add_public(line)
        if (is_public) is_public = line(len(line):) == '&'
      end associate
    end do
    parts = parts//'='//end_of_line//names_of_data(library(first:))

  contains

    subroutine add_procedure(line)
      character(len=*), intent(in) :: line
      integer :: at
      at = index(line, 'subroutine ') + 11
      if (at == 11) at = index(line, 'function ') + 9
      if (at == 9) return
      call add_name(line(at:scan(line//'(', '(') - 1))
      list = list//'l '//line(at:scan(line//'(', '(') - 1)//' 0'//end_of_line//end_of_line
    end subroutine add_procedure

    subroutine add_public(line)
      character(len=*), intent(in) :: line
      integer :: i, first
      first = 0
      do i = 1, len(line)
        if (verify(line(i:i), 'abcdefghijklmnopqrstuvwxyz0123456789_') == 0) then
          if (first == 0) first = i
          if (i < len(line)) cycle
        end if
        if (first > 0) call add_name(line(first:i - merge(0, 1, i == len(line) .and. line(i:i) /= '&')))
        first = 0
      end do
    end subroutine add_public

    subroutine add_name(full)                        ! power_r8_i8 is power for a program, call_time_any time
      character(len=*), intent(in) :: full
      integer :: begin, length, bar
      if (full == 'public') return
      if (index(full, 'power_') == 1) call add_word('**')
      begin = 1
      if (index(full, 'call_') == 1) begin = 6
      length = len(full)
      do
        call add_word(full(begin:length))
        bar = index(full(begin:length), '_', back=.true.)
        if (bar < 2) return
        if (.not. is_kind(full(begin + bar:length))) return
        length = begin + bar - 2
      end do
    end subroutine add_name

    function is_kind(part) result(answer)            ! r8, i16, t or any at the end of a name
      character(len=*), intent(in) :: part
      logical :: answer
      answer = part == 'any'
      if (len(part) > 0 .and. .not. answer) answer = scan(part(1:1), 'rciuwtl') > 0 .and. verify(part(2:), '0123456789') == 0
    end function is_kind

    subroutine add_word(word)
      character(len=*), intent(in) :: word
      if (index(end_of_line//head, end_of_line//'w '//word//end_of_line) == 0) head = head//'w '//word//end_of_line
    end subroutine add_word

  end function divide_library

  function names_of_data(stored) result(names)       ! of modules, not of constants without a name. And the short procedures
    character(len=*), intent(in) :: stored
    character(len=:), allocatable :: names
    integer :: at, first, last, begin, bytes
    names = ''
    at = 1
    do while (at > 0)
      call next_line(stored, at, first, last)
      if (index(stored(first:last), 'o ') == 1) then
        begin = first
        read (stored(first + index(stored(first + 2:last), ' ') + 2:last), *) bytes
        do while (last >= first)                     ! up to the empty line
          call next_line(stored, at, first, last)
        end do
        at = at + bytes
        names = names//stored(begin:at - 1)
        cycle
      end if
      if (index(stored(first:last), 'd ') /= 1 .or. stored(first + 2:min(first + 2, last)) == '.') cycle
      if (scan(stored(first + 2:last), ' ') == 0 .or. verify(stored(first + index(stored(first + 2:last), ' ') + 2:last), &
                                                             '0123456789') > 0) cycle
      names = names//stored(first:first + index(stored(first + 2:last), ' ') + 1)//'0'//end_of_line//end_of_line
    end do
  end function names_of_data

  ! The library for this source. is_whole: nothing is left out
  function choose_library(parts, source, is_whole) result(library)
    character(len=*), intent(in) :: parts, source
    logical, intent(in) :: is_whole
    character(len=:), allocatable :: library, left_out
    integer, parameter :: limit = 100
    integer :: count, at, first, last, i, k, text(limit), list(limit), behind(limit), name_first(limit), name_last(limit)
    integer :: uses, use_of(limit), use_first(limit), use_last(limit), text_bytes, list_bytes
    logical :: is_needed(limit), has_power, has_wide
    character(len=*), parameter :: wide_words(*) = [character(len=13) :: '10', '16', 'real80', 'real128', 'int128', 'uint128', &
      'c_float128', 'c_long_double', 'c_int128_t', 'ucs4', 'iso_10646']
    type(word_set) :: words
    if (.not. is_whole) call add_words(words, lower(source))
    has_power = index(source, '**') > 0
    has_wide = .false.                               ! kinds that need the modules with wide in their name
    do i = 1, size(wide_words)
      if (.not. is_whole) has_wide = has_wide .or. has_word(words, trim(wide_words(i)))
    end do
    count = 0
    uses = 0
    at = 1
    do
      call next_line(parts, at, first, last)
      if (parts(first:first) == '=') exit
      count = count + 1
      name_first(count) = first + 2
      name_last(count) = first + index(parts(first + 2:last), ' ')
      read (parts(name_last(count) + 1:last), *) text_bytes, list_bytes
      is_needed(count) = is_whole
      do
        first = at
        if (parts(at:at + 1) /= 'w ' .and. parts(at:at + 1) /= 'u ') exit
        call next_line(parts, at, first, last)
        if (parts(first:first) == 'u') then
          uses = uses + 1
          use_of(uses) = count
          use_first(uses) = first + 2
          use_last(uses) = last
        else if (.not. is_needed(count) .and. (has_wide .or. index(parts(name_first(count):name_last(count)), 'wide') == 0)) then
          is_needed(count) = has_word(words, parts(first + 2:last))
          if (has_power .and. .not. is_needed(count)) is_needed(count) = parts(first + 2:last) == '**'
        end if
      end do
      text(count) = at
      list(count) = at + text_bytes
      behind(count) = list(count) + list_bytes
      at = behind(count)
    end do
    do i = uses, 1, -1                               ! a module stands behind those that it uses
      if (.not. is_needed(use_of(i))) cycle
      do k = 1, count
        if (parts(name_first(k):name_last(k)) == parts(use_first(i):use_last(i))) is_needed(k) = .true.
      end do
    end do
    library = '!$fo language(2023)'//end_of_line
    if (index(source(:min(len(source), 40)), 'language(gnu)') > 0) library = '!$fo language(gnu)'//end_of_line     ! one set of rules
    left_out = ''
    do i = 1, count
      if (is_needed(i)) library = library//parts(text(i):list(i) - 1)
      if (.not. is_needed(i)) left_out = left_out//parts(list(i):behind(i) - 1)
    end do
    library = library//achar(0)//left_out//parts(at:)
  end function choose_library

end module library_parts
