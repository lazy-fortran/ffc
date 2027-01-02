! From a file on disk to the text that the compiler reads: preprocessed, with its include files, and with the first line that names
! its form. Lines that say where a text comes from (# 12 "file") keep the places for messages.
module driver_sources
  use driver_system, only: own_system, own_folder
  use driver_files, only: text, append, has, read_file, file_exists, folder_of, ending_of, stop_with, stop_at, &
                          next_line, number_text, lower
  use preprocessor, only: is_loose, preprocess_file
  implicit none
  private
  public :: source_options, read_source, preprocess, is_fortran_name, directives_of

  type :: source_options
    type(text), allocatable :: includes(:)           ! folders
    type(text), allocatable :: defines(:)            ! -DNAME=VALUE and -UNAME
    logical :: is_preprocessed = .false.             ! -cpp for every name
    logical :: is_not_preprocessed = .false.         ! -nocpp
    logical :: is_fixed = .false.                    ! -ffixed-form for every name
    logical :: is_free = .false.
    logical :: has_escapes = .false.
    logical :: has_old_formats = .false., has_structures = .false.
    logical :: has_openmp = .false., has_openacc = .false.
    logical :: has_avx2 = .false., has_fma = .false.             ! the processor of the program
    logical :: has_wide_functions = .false.          ! of real32, more at once and less exact
    logical :: has_exact_functions = .false.
    logical :: is_for_debugging = .false.            ! includes the next one, and do concurrent runs in one thread
    logical :: keeps_file_calls = .false.            ! no procedure of another file in place of its call
    logical :: shares_no_loops = .false.             ! do concurrent runs in one thread
    logical :: keeps_sums = .false.                  ! sum, dot_product, matmul and norm2 add from the first element to the last
    logical :: has_free_terms = .false.              ! also s = s + x adds them in any order
    logical :: has_signed_zeros = .true.             ! +0 is another number than -0
    logical :: keeps_parentheses = .true., keeps_quotients = .true., keeps_products = .false.
    logical :: has_long_includes = .false.           ! include can go on in the next lines
    character(len=:), allocatable :: language        ! -std=, otherwise that of gfortran
    character(len=:), allocatable :: processor_words ! for the first line, empty for x86-64
    character(len=:), allocatable :: kinds           ! of numbers without a kind, for the first line
    integer :: debug_lines = 0                       ! those with D in column 1. 1: comments, 2: statements
    integer :: free_width = 0                        ! in free form, 0: as long as it is
    integer :: width = 72                            ! of a line in fixed form, 0: as long as it is
    logical :: is_for_fortos = .false.
  end type source_options

  character(len=*), parameter :: known(*) = [character(len=48) :: '__GFORTRAN__=1', '__FFC__=1', '_LANGUAGE_FORTRAN=1', &
    '__GNUC__=16', '__GNUC_MINOR__=1', '__GNUC_PATCHLEVEL__=0', '__VERSION__="16.1.0 (ffc)"', &
    '__LP64__=1', '_LP64=1', '__CHAR_BIT__=8', '__SIZEOF_INT__=4', &
    '__SIZEOF_LONG__=8', '__SIZEOF_LONG_LONG__=8', '__SIZEOF_SHORT__=2', '__SIZEOF_POINTER__=8', '__SIZEOF_FLOAT__=4', &
    '__SIZEOF_DOUBLE__=8', '__SIZEOF_SIZE_T__=8', '__ORDER_LITTLE_ENDIAN__=1234', '__ORDER_BIG_ENDIAN__=4321', &
    '__BYTE_ORDER__=1234', '__GFC_INT_1__=1', '__GFC_INT_2__=1', '__GFC_INT_8__=1', '__GFC_INT_16__=1', &
    '__GFC_REAL_10__=1', '__GFC_REAL_16__=1']

  character(len=:), allocatable :: main_name         ! the source that is not included

contains

  function is_fortran_name(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    select case (lower(ending_of(name)))
    case ('f', 'for', 'ftn', 'f77', 'fpp', 'f90', 'f95', 'f03', 'f08', 'f18', 'f23')
      answer = .true.
    case default
      answer = .false.
    end select
  end function is_fortran_name

  function has_fixed_name(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    select case (lower(ending_of(name)))
    case ('f', 'for', 'ftn', 'f77', 'fpp')
      answer = .true.
    case default
      answer = .false.
    end select
  end function has_fixed_name

  function wants_preprocessor(name, options) result(answer)
    character(len=*), intent(in) :: name
    type(source_options), intent(in) :: options
    logical :: answer
    character(len=:), allocatable :: ending
    ending = ending_of(name)
    answer = options%is_preprocessed .or. lower(ending) == 'fpp'
    if (len(ending) > 0) answer = answer .or. ending(1:1) == 'F'
    if (options%is_not_preprocessed) answer = .false.
  end function wants_preprocessor

  subroutine preprocess(name, options, content)
    character(len=*), intent(in) :: name
    type(source_options), intent(in) :: options
    character(len=:), allocatable, intent(out) :: content
    type(text), allocatable :: settings(:), folders(:)
    integer :: i, columns
    do i = 1, size(known)
      if (options%processor_words /= '' .and. index(known(i), 'REAL_10') > 0) cycle    ! not on ARM64
      call append(settings, '-D'//trim(known(i)))
    end do
    if (is_loose) then                               ! gfortran does not tell the processor, all others do
      if (options%processor_words == '') call append(settings, '-D__x86_64__=1')
      if (options%processor_words /= '') call append(settings, '-D__aarch64__=1')
    end if
    if (options%is_for_fortos) call append(settings, '-D__fortos__=1')
    if (options%has_openmp) call append(settings, '-D_OPENMP=202111')
    if (options%has_openacc) call append(settings, '-D_OPENACC=201711')
    if (allocated(options%defines)) then
      do i = 1, size(options%defines)
        call append(settings, options%defines(i)%s)
      end do
    end if
    allocate (folders(0))
    if (allocated(options%includes)) then
      do i = 1, size(options%includes)
        call append(folders, options%includes(i)%s)
      end do
    end if
    if (options%has_openmp .and. own_system /= 'fortos') then          ! #include "omp_lib.h"
      call append(folders, own_folder()//'/include')
    end if
    columns = -1
    if ((has_fixed_name(name) .or. options%is_fixed) .and. .not. options%is_free) columns = options%width
    call preprocess_file(name, settings, folders, columns, content)
  end subroutine preprocess

  function directives_of(options) result(words)      ! which directives are statements, for the first line of a source
    type(source_options), intent(in) :: options
    character(len=:), allocatable :: words
    words = ''
    if (options%has_openmp) words = 'openmp'
    if (options%has_openacc) words = 'openacc'
    if (options%has_openmp .and. options%has_openacc) words = 'openmp,openacc'
    if (words /= '') words = ' directives('//words//')'
    if (options%is_for_fortos) words = words//' threads(one)'
  end function directives_of

  subroutine read_source(name, options, content)     ! with a first line and an end of the last one
    character(len=*), intent(in) :: name
    type(source_options), intent(in) :: options
    character(len=:), allocatable, intent(out) :: content
    character(len=:), allocatable :: source, header
    character(len=*), parameter :: end_of_line = new_line('a')
    logical :: is_there, is_fixed
    integer :: at, first, last, start, behind
    if (wants_preprocessor(name, options)) then
      call preprocess(name, options, source)
    else
      call read_file(name, source, is_there)
      if (.not. is_there) call stop_with('cannot read '//name)
      call make_utf8(source)
    end if
    is_fixed = (has_fixed_name(name) .or. options%is_fixed) .and. .not. options%is_free
    header = '!$fo language(gnu) links(c)'
    if (allocated(options%language)) header = '!$fo language('//options%language//') links(c)'
    if (len(source) > 10) then
      if (source(:4) == '!$fo') then                 ! the file names its language itself
        at = 1
        call next_line(source, at, first, last)
        start = index(source(:last), 'language(')
        if (start > 0) then
          behind = start + index(source(start:last), ')') - 1
          header = '!$fo '//source(start:behind)//' links(c)'
          if (index(source(:last), 'form(fixed)') > 0) is_fixed = .true.
          if (index(source(:last), 'escapes(backslash)') > 0) header = header//' escapes(backslash)'
        end if
      end if
    end if
    header = header//options%processor_words//directives_of(options)
    if (allocated(options%kinds)) header = header//options%kinds
    if (options%has_avx2) header = header//' has(avx2)'
    if (options%has_fma) header = header//' has(fma)'
    if (options%has_wide_functions) header = header//' functions(lanes)'
    if (options%has_exact_functions) header = header//' functions(exact)'
    if (options%keeps_file_calls .or. options%is_for_debugging) header = header//' calls(files)'
    if (options%shares_no_loops .or. options%is_for_debugging) header = header//' loops(one)'
    if (options%keeps_sums) header = header//' sums(ordered)'
    if (options%has_free_terms) header = header//' terms(free)'
    if (.not. options%has_signed_zeros) header = header//' zeros(free)'
    if (.not. options%keeps_parentheses) header = header//' parentheses(free)'
    if (.not. options%keeps_quotients) header = header//' quotients(free)'
    if (options%keeps_products) header = header//' products(rounded)'
    if (is_fixed) header = header//' form(fixed)'
    if (is_fixed .and. (options%width /= 72 .or. wants_preprocessor(name, options))) header = header//' columns(any)'
    if (options%has_old_formats) header = header//' formats(old)'
    if (options%has_structures) header = header//' structures(dec)'
    if (options%has_escapes) header = header//' escapes(backslash)'
    content = header//end_of_line//place_line(1, name)
    main_name = name
    call add_lines(name, source, is_fixed, options, 0, content)
  end subroutine read_source

  ! A file in UTF-16 or UTF-32, which its first bytes show
  subroutine make_utf8(source)
    character(len=:), allocatable, intent(inout) :: source
    character(len=:), allocatable :: new
    character(len=4) :: head
    integer :: size, i, k, code, second, used
    logical :: is_low_first
    head = source(:min(4, len(source)))
    if (head == achar(0)//achar(0)//char(254)//char(255) .or. head == char(255)//char(254)//achar(0)//achar(0)) then
      size = 4
    else if (head(:2) == char(254)//char(255) .or. head(:2) == char(255)//char(254)) then
      size = 2
    else
      return
    end if
    is_low_first = head(1:1) == char(255)
    allocate (character(len=2*len(source)) :: new)
    used = 0
    i = size + 1
    do while (i + size - 1 <= len(source))
      code = unit_at(i)
      i = i + size
      if (size == 2 .and. code >= 55296 .and. code < 56320 .and. i < len(source)) then        ! two units for one letter
        second = unit_at(i)
        i = i + size
        code = 65536 + 1024*(code - 55296) + second - 56320
      end if
      if (code < 128) then
        k = 0
        call put(code)
      else if (code < 2048) then
        k = 1
        call put(192 + code/64)
      else if (code < 65536) then
        k = 2
        call put(224 + code/4096)
      else
        k = 3
        call put(240 + code/262144)
      end if
      do k = k - 1, 0, -1
        call put(128 + mod(code/64**k, 64))
      end do
    end do
    source = new(:used)

  contains

    integer function unit_at(at)
      integer, intent(in) :: at
      integer :: j
      unit_at = 0
      do j = 0, size - 1
        if (is_low_first) unit_at = 256*unit_at + ichar(source(at + size - 1 - j:at + size - 1 - j))
        if (.not. is_low_first) unit_at = 256*unit_at + ichar(source(at + j:at + j))
      end do
    end function unit_at

    subroutine put(byte)
      integer, intent(in) :: byte
      used = used + 1
      new(used:used) = char(byte)
    end subroutine put
  end subroutine make_utf8

  function place_line(line, name) result(s)
    integer, intent(in) :: line
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: s
    s = '# '//number_text(line)//' "'//name//'"'//new_line('a')
  end function place_line

  recursive subroutine add_lines(name, source, is_fixed, options, depth, content)
    character(len=*), intent(in) :: name, source
    logical, intent(in) :: is_fixed
    type(source_options), intent(in) :: options
    integer, intent(in) :: depth
    character(len=:), allocatable, intent(inout) :: content
    character(len=:), allocatable :: line, included, path, now, result_text
    integer :: at, first, last, number, used, status, i
    logical :: is_continued, is_cut
    is_continued = .false.
    is_cut = depth == 0 .and. wants_preprocessor(name, options)            ! by the preprocessor, in front of the macros
    allocate (character(len=len(source) + len(source)/8 + 1000) :: result_text)
    used = 0
    now = name                                       ! the preprocessor names others
    number = 0
    at = 1
    if (len(source) == 0) at = 0
    do while (at > 0)
      call next_line(source, at, first, last)
      number = number + 1
      line = source(first:last)
      if (len(line) > 0) then
        if (line(len(line):) == achar(13)) line = line(:len(line) - 1)
      end if
      if (len(line) > 0) then
        if (line(1:1) == '#') then
          i = index(line, '"')
          read (line(2:), *, iostat=status) number
          if (status /= 0 .or. i == 0) cycle
          number = number - 1
          now = line(i + 1:i + index(line(i + 1:), '"') - 1)
          if (now(1:min(1, len(now))) == '<') cycle
          call add(place_line(number + 1, now))
          cycle
        end if
        if (options%has_openmp) call open_condition(line, is_fixed, is_continued)
        call find_include(line, path)
        if (path == '' .and. (is_fixed .or. options%has_long_includes)) &
          call find_long_include(line, source, is_fixed, options, is_continued, at, number, path)
        if (path == 'omp_lib.h') then
          call add(line//new_line('a'))              ! the compiler takes the module
          cycle
        end if
        if (path /= '') then
          if (depth > 30) call stop_with(name//': too many include files inside of each other')
          call find_file(path, now, number, options, included)
          call add(place_line(1, path))
          call flush_text()
          call add_lines(path, included, is_fixed, options, depth + 1, content)
          call add(place_line(number + 1, now))
          cycle
        end if
        if (is_fixed .and. options%width > 0 .and. len(line) > options%width .and. .not. is_cut) then
          if (index(line(:7), achar(9)) == 0) line = line(:options%width)
        end if
        if (.not. is_fixed .and. options%free_width > 0) line = line(:min(options%free_width, len(line)))
        if (is_fixed .and. (options%width > 72 .or. is_cut .and. options%width > 0) .and. scan(line(1:1), 'cC*!') == 0) then       ! a text can go on in the next line
          if (index(line, achar(9)) == 0) line = line//repeat(' ', max(options%width - len(line), 0))
        end if
        if (is_fixed .and. options%debug_lines > 0 .and. scan(line(1:1), 'dD') > 0) then
          line(1:1) = merge('c', ' ', options%debug_lines == 1)
        end if
      end if
      call add(line//new_line('a'))
    end do
    call flush_text()

  contains

    subroutine add(s)
      character(len=*), intent(in) :: s
      character(len=:), allocatable :: larger
      if (used + len(s) > len(result_text)) then
        allocate (character(len=2*(used + len(s))) :: larger)
        larger(:used) = result_text(:used)
        call move_alloc(larger, result_text)
      end if
      result_text(used + 1:used + len(s)) = s
      used = used + len(s)
    end subroutine add

    subroutine flush_text()
      content = content//result_text(:used)
      used = 0
    end subroutine flush_text
  end subroutine add_lines

  ! !$ use omp_lib becomes a statement with -fopenmp. is_continued: such a line before ended with &
  subroutine open_condition(line, is_fixed, is_continued)
    character(len=*), intent(inout) :: line
    logical, intent(in) :: is_fixed
    logical, intent(inout) :: is_continued
    integer :: i, comment
    if (is_fixed) then
      if (len(line) < 3) return
      if (index('!cC*', line(1:1)) == 0 .or. line(2:2) /= '$') return
      i = index(line(3:min(5, len(line))), achar(9))                 ! a tab ends the label
      if (i == 0) i = 3
      if (verify(line(3:min(2 + i, len(line))), ' 0123456789'//achar(9)) > 0) return
      if (len(line) > 5 .and. index(line, achar(9)) == 0) then
        if (line(6:6) /= ' ' .and. line(6:6) /= '0' .and. line(3:5) /= ' ') return             ! a label on a continuation line
      end if
      line(1:2) = '  '
    else
      i = verify(line, ' '//achar(9))
      if (i == 0 .or. i + 2 > len(line)) return
      if (line(i:i + 1) /= '!$') then
        if (line(i:i) /= '!') is_continued = .false.
        return
      end if
      if (.not. is_continued .and. index(' &'//achar(9), line(i + 2:i + 2)) == 0) return
      line(i:i + 1) = '  '
      if (index(' &'//achar(9), line(i + 2:i + 2)) == 0) line(i + 1:i + 1) = '&'       ! !$2 goes on in the middle of 42
      comment = index(line, '!')
      if (comment == 0) comment = len(line) + 1
      is_continued = line(len_trim(line):) == '&' .or. line(max(len_trim(line(:comment - 1)), 1):comment - 1) == '&'
    end if
  end subroutine open_condition

  ! In old Fortran include is a statement that can go on in the next lines. at, number: of the line behind it
  subroutine find_long_include(line, source, is_fixed, options, is_continued, at, number, path)
    character(len=*), intent(in) :: line, source
    logical, intent(in) :: is_fixed
    type(source_options), intent(in) :: options
    logical, intent(in) :: is_continued
    integer, intent(inout) :: at, number
    character(len=:), allocatable, intent(out) :: path
    character(len=:), allocatable :: next, statement
    character(len=1) :: mark
    logical :: goes_on, is_condition
    integer :: ahead, count, first, last, i, behind, used
    path = ''
    statement = ''
    behind = at
    used = number
    mark = ' '
    next = line
    ahead = at
    count = number
    is_condition = is_continued
    if (is_fixed) then
      if (len(next) < 6) return
      if (next(1:5) /= ' ' .or. scan(next(6:6), ' 0') == 0) return
    end if
    do
      goes_on = is_fixed
      if (is_fixed) next = next(7:min(len(next), merge(options%width, len(next), options%width > 0)))
      do i = 1, len(next)
        if (mark /= ' ') then
          if (next(i:i) == mark) mark = ' '
        else if (next(i:i) == '!') then
          exit
        else if (scan(next(i:i), '''"') > 0) then
          mark = next(i:i)
        end if
        if (.not. is_fixed .and. next(i:i) == '&') then
          first = verify(next(i + 1:), ' '//achar(9))
          if (first > 0) goes_on = next(i + first:i + first) == '!'
          if (first == 0) goes_on = .true.
          if (goes_on) exit
        end if
        if (is_fixed .and. next(i:i) == ' ' .and. mark == ' ') cycle
        statement = statement//next(i:i)
      end do
      statement = trim(adjustl(statement))
      first = min(len(statement), 7)
      if (lower(statement(:first)) /= 'include'(:first)) return
      if (.not. goes_on) exit
      do
        if (ahead == 0) exit
        first = ahead
        call next_line(source, ahead, first, last)
        next = source(first:last)
        if (options%has_openmp) call open_condition(next, is_fixed, is_condition)
        count = count + 1
        i = verify(next, ' '//achar(9))
        if (i == 0) cycle
        if (next(i:i) == '!' .and. (i /= 6 .or. .not. is_fixed)) cycle
        if (is_fixed .and. scan(next(1:1), 'cC*') > 0) cycle
        exit
      end do
      if (is_fixed) then
        if (count == number .or. len(next) < 6) exit
        if (next(1:5) /= ' ' .or. scan(next(6:6), ' 0') > 0) exit
        behind = ahead
        used = count
      else
        i = verify(next, ' '//achar(9))
        if (i == 0) return
        if (next(i:i) == '&') then
          next = next(i + 1:)
        else if (mark == ' ') then
          next = ' '//next
        end if
      end if
    end do
    call find_include(statement, path)
    if (path == '') return
    if (.not. is_fixed) behind = ahead
    if (.not. is_fixed) used = count
    at = behind
    number = used
  end subroutine find_long_include

  subroutine find_include(line, path)                ! include 'path', otherwise nothing
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: path
    character(len=1) :: mark
    integer :: i, first, last
    path = ''
    i = verify(line, ' '//achar(9))
    if (i == 0 .or. i + 9 > len(line)) return
    if (lower(line(i:i + 6)) /= 'include') return
    first = i + 6 + verify(line(i + 7:), ' '//achar(9))
    if (first < i + 7) return
    mark = line(first:first)
    if (mark /= '''' .and. mark /= '"') return
    last = first + index(line(first + 1:), mark)
    if (last <= first + 1) return
    path = line(first + 1:last - 1)
  end subroutine find_include

  subroutine find_file(path, now, number, options, content)
    character(len=:), allocatable, intent(inout) :: path
    character(len=*), intent(in) :: now
    integer, intent(in) :: number                    ! of the line
    type(source_options), intent(in) :: options
    character(len=:), allocatable, intent(out) :: content
    logical :: is_there
    integer :: i
    if (path(1:1) == '/') then
      call read_file(path, content, is_there)
      if (is_there) return
    else
      call read_file(folder_of(now)//path, content, is_there)
      if (is_there) then
        path = folder_of(now)//path
        return
      end if
      call read_file(path, content, is_there)
      if (is_there) return
      call read_file(folder_of(main_name)//path, content, is_there)
      if (is_there) then
        path = folder_of(main_name)//path
        return
      end if
      if (allocated(options%includes)) then
        do i = 1, size(options%includes)
          call read_file(options%includes(i)%s//'/'//path, content, is_there)
          if (.not. is_there) cycle
          path = options%includes(i)%s//'/'//path
          return
        end do
      end if
    end if
    call stop_at(now, number, 'cannot open the include file '//path)
  end subroutine find_file

end module driver_sources
