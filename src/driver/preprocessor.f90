!> The preprocessor of Fortran sources, as gfortran -cpp: the one of C before 1989, which works on characters and not on tokens.
!> - Only a # in the first column begins a directive.
!> - A comment /* */ leaves nothing, so a/**/b joins two names. There is no # and no ## for that, and // stays.
!> - Names are replaced everywhere outside of quotes, also behind a digit. The names of arguments are replaced in quotes, too.
!> - Arguments are put in as they are, and the result is read again together with the text behind it.
!>
!> The text that is still to be read is one string. Behind the text of a macro stands a mark, up to which the macro is open.
module preprocessor
  use, intrinsic :: iso_fortran_env, only: int64, error_unit
  use driver_files, only: text, read_file, folder_of, stop_at, stop_with, next_line, number_text
  use condition_values, only: find_value
  use c_numbers, only: digit_value
  implicit none
  private
  public :: preprocess_file, is_loose

  !> As other preprocessors for Fortran: comments have no macros and no other comments, 1_kind has the macro kind, a(1, 2) is no
  !> macro with one argument, and $ is a letter
  logical :: is_loose = .false.

  integer, parameter :: no_list = -1                 ! a macro without ( )

  type :: macro_record
    character(len=:), allocatable :: name
    character(len=:), allocatable :: body            !! argument_mark and two characters with its number stand for an argument
    integer :: arguments = no_list                   !! their number
    integer :: opened = 0                            !! how often it is being read
    integer :: next = 0                              !! with the same place in bucket
    integer :: special = 0                           !! number in special_name, its text changes
    logical :: is_there = .true.                     !! no #undef since
  end type macro_record

  integer, parameter :: deepest = 20                 ! a macro with ( ) in itself
  integer, parameter :: buckets = 4096
  character(len=1), parameter :: end_mark = achar(1), argument_mark = achar(2), line_mark = achar(3), comment_mark = achar(4), &
    quote_mark = "'", newline = achar(10)
  character(len=*), parameter :: blanks = ' '//line_mark//comment_mark//achar(9)//achar(11)//achar(12)//achar(13)
  character(len=*), parameter :: letters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$'
  character(len=*), parameter :: name_characters = letters//'0123456789'
  character(len=*), parameter :: special_name(8) = [character(len=17) :: '__LINE__', '__FILE__', '__BASE_FILE__', '__DATE__', &
    '__TIME__', '__TIMESTAMP__', '__COUNTER__', '__INCLUDE_LEVEL__']

  type(macro_record), allocatable :: macro(:)
  integer :: macros, bucket(0:buckets - 1)
  integer, allocatable :: opened(:)                  ! macros whose text is being read, the inner ones last
  integer :: open_count, counter
  character(len=:), allocatable :: output, main_name
  integer :: used                                    ! of output
  type(text), allocatable :: folders(:)
  integer :: width                                   ! of a line in fixed form, 0: any, -1: free form

contains

  !> settings: -DNAME, -DNAME=VALUE and -UNAME, given_folders: for #include
  !> columns: of a line in fixed form, 0: as many as it has, -1: free form
  subroutine preprocess_file(name, settings, given_folders, columns, content)
    character(len=*), intent(in) :: name
    type(text), intent(in) :: settings(:), given_folders(:)
    integer, intent(in) :: columns
    character(len=:), allocatable, intent(out) :: content
    character(len=:), allocatable :: source
    logical :: is_there
    integer :: i
    call read_file(name, source, is_there)
    if (.not. is_there) call stop_with('cannot read '//name)
    macros = 0
    bucket = 0
    open_count = 0
    counter = 0
    used = 0
    if (allocated(macro)) deallocate (macro)
    allocate (macro(256))
    if (.not. allocated(opened)) allocate (opened(64))
    output = repeat(' ', len(source) + len(source)/4 + 1000)
    folders = given_folders
    width = columns
    main_name = name
    do i = 1, size(special_name)
      call define(trim(special_name(i)), '', no_list)
      macro(macros)%special = i
    end do
    do i = 1, size(settings)
      call set_from_command(settings(i)%s)
    end do
    call read_lines(name, source, 0)
    content = output(:used)
  end subroutine preprocess_file

  subroutine set_from_command(s)
    character(len=*), intent(in) :: s
    integer :: at
    if (s(:2) == '-U') then
      call forget(s(3:))
      return
    end if
    at = index(s, '=')
    if (at == 0) then
      call define_from(s(3:)//' 1', main_name, 1)
    else
      call define_from(s(3:at - 1)//' '//s(at + 1:), main_name, 1)
    end if
  end subroutine set_from_command

  ! ------ Macros

  pure integer function bucket_of(name)
    character(len=*), intent(in) :: name
    integer :: i
    bucket_of = 0
    do i = 1, len(name)
      bucket_of = modulo(31*bucket_of + iachar(name(i:i)), buckets)
    end do
  end function bucket_of

  integer function macro_with(name)                  ! 0: there is none
    character(len=*), intent(in) :: name
    macro_with = bucket(bucket_of(name))
    do while (macro_with > 0)
      if (macro(macro_with)%is_there .and. len(macro(macro_with)%name) == len(name)) then
        if (macro(macro_with)%name == name) return
      end if
      macro_with = macro(macro_with)%next
    end do
  end function macro_with

  subroutine forget(name)
    character(len=*), intent(in) :: name
    integer :: m
    m = macro_with(name)
    if (m > 0) macro(m)%is_there = .false.
  end subroutine forget

  subroutine define(name, body, arguments)
    character(len=*), intent(in) :: name, body
    integer, intent(in) :: arguments
    type(macro_record), allocatable :: larger(:)
    integer :: b
    call forget(name)
    if (macros == size(macro)) then
      allocate (larger(2*macros))
      larger(:macros) = macro
      call move_alloc(larger, macro)
    end if
    macros = macros + 1
    b = bucket_of(name)
    macro(macros)%name = name
    macro(macros)%body = body
    macro(macros)%arguments = arguments
    macro(macros)%next = bucket(b)
    bucket(b) = macros
  end subroutine define

  subroutine define_from(s, file, line)              ! NAME text or NAME(a, b) text
    character(len=*), intent(in) :: s, file
    integer, intent(in) :: line
    character(len=:), allocatable :: name, body, rest
    type(text), allocatable :: argument(:)
    integer :: at, last, i, k
    at = verify(s//'?', blanks)
    last = end_of_name(s, at)
    if (last < at) then
      if (at > len(s)) call stop_at(file, line, 'no macro name given in #define')
      call stop_at(file, line, 'macro names must be identifiers')
    end if
    name = s(at:last)
    if (index(name, '$') > 0 .and. .not. is_loose .or. name == 'defined') call stop_at(file, line, 'no name for a macro: '//name)
    allocate (argument(0))
    at = last + 1
    if (s(at:min(at, len(s))) /= '(') then
      rest = trimmed(s(at:))
      body = ''
      do i = 1, len(rest)
        if (rest(i:i) /= comment_mark .and. rest(i:i) /= line_mark) body = body//rest(i:i)
      end do
      call define(name, body, no_list)
      return
    end if
    at = at + 1
    do
      at = at + verify(s(at:)//'?', blanks) - 1
      if (s(at:min(at, len(s))) == ')' .and. size(argument) == 0) exit
      last = end_of_name(s, at)
      if (last < at) call stop_at(file, line, 'syntax error in macro parameter list')
      do i = 1, size(argument)
        if (argument(i)%s == s(at:last)) call stop_at(file, line, 'duplicate macro parameter '//s(at:last))
      end do
      argument = [argument, text(s(at:last))]
      at = last + 1
      at = at + verify(s(at:)//'?', blanks) - 1
      if (s(at:min(at, len(s))) == ')') exit
      if (s(at:min(at, len(s))) /= ',') call stop_at(file, line, 'syntax error in macro parameter list')
      at = at + 1
    end do
    body = ''
    rest = trimmed(s(at + 1:))
    i = 1
    do while (i <= len(rest))
      last = end_of_name(rest, i)
      if (last < i) then
        if (rest(i:i) /= comment_mark .and. rest(i:i) /= line_mark) body = body//rest(i:i)
        i = i + 1
        cycle
      end if
      do k = size(argument), 1, -1
        if (argument(k)%s == rest(i:last) .and. len(argument(k)%s) == last - i + 1) exit
      end do
      if (k > 0) then
        body = body//argument_mark//achar(32 + k/64)//achar(32 + mod(k, 64))
      else
        body = body//rest(i:last)
      end if
      i = last + 1
    end do
    call define(name, body, size(argument))
  end subroutine define_from

  function trimmed(s) result(t)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: t
    integer :: first
    first = verify(s, blanks)
    t = ''
    if (first > 0) t = s(first:verify(s, blanks, back=.true.))
  end function trimmed

  pure integer function end_of_name(s, at)           ! at - 1: no name begins there
    character(len=*), intent(in) :: s
    integer, intent(in) :: at
    end_of_name = at - 1
    if (at > len(s)) return
    if (index(letters, s(at:at)) == 0) return
    end_of_name = at + verify(s(at:)//'?', name_characters) - 2
  end function end_of_name

  ! ------ Files

  subroutine put(s)
    character(len=*), intent(in) :: s
    if (used + len(s) > len(output)) output = output(:used)//repeat(' ', used + len(s))
    output(used + 1:used + len(s)) = s
    used = used + len(s)
  end subroutine put

  subroutine put_place(line, name, change)           ! change: 1 behind it if an included file begins, 2 if it has ended
    integer, intent(in) :: line
    character(len=*), intent(in) :: name, change
    call put('# '//number_text(line)//' '//in_quotes(name)//change//newline)
  end subroutine put_place

  recursive subroutine read_lines(name, source, depth)
    character(len=*), intent(in) :: name, source
    integer, intent(in) :: depth
    character(len=:), allocatable :: line, now
    integer, allocatable :: state(:)                 ! of each #if: 1: these lines count, 0: later ones can, -1: none any more
    integer, allocatable :: begun(:)                 ! its line
    logical, allocatable :: has_else(:)
    logical :: in_directive
    character(len=:), allocatable :: own_name        ! #line does not change it
    integer :: at, number, lines
    integer :: comment_lines                         ! of a directive, which count from its beginning
    integer :: skipped                               ! lines of a directive in front of its operand
    integer :: number_of_part                        ! of the line of a condition that is being read
    integer :: taken                                 ! characters of the next line that belong to a name in this one
    allocate (state(0), begun(0), has_else(0))
    now = name
    own_name = name
    in_directive = .false.
    skipped = 0
    taken = 0
    number = 1
    at = 1
    if (source(:min(3, len(source))) == char(239)//char(187)//char(191)) at = 4     ! the mark of UTF-8
    if (at > len(source)) at = 0
    call put_place(1, name, trim(merge(' 1', '  ', depth > 0)))
    do while (at > 0)
      lines = 0
      call take_line(line)
      if (taken > 0) line(7:6 + taken) = ' '
      taken = 0
      if (line(1:min(1, len(line))) == '#') then
        call obey(line(2:))
      else if (is_loose .and. is_comment(line) .and. all(state == 1)) then
        call put(line)
      else if (all(state == 1)) then
        if (width >= 0) call join_name(line)
        if (width >= 0 .and. goes_on_from(line)) then          ! the mark in column 6 belongs to no name
          call put(line(:6))
          line = line(7:)
        end if
        call replace(line, .false.)
        call put(line)
      end if
      call put(repeat(newline, lines))
      number = number + lines
    end do
    if (size(state) > 0) call stop_at(now, begun(size(begun)), 'unterminated #if')

  contains

    logical function is_comment(line)
      character(len=*), intent(in) :: line
      if (width >= 0) then
        is_comment = scan(line(1:min(1, len(line))), 'cC*!') > 0
      else
        is_comment = index(adjustl(line), '!') == 1
      end if
      if (is_comment) is_comment = scan(line, '$') == 0                     ! directives can have macros
    end function is_comment

    integer function last_line()                     ! for messages and __LINE__: the last one read
      last_line = number + max(lines, 1) - 1
    end function last_line

    logical function goes_on_from(line)              ! a further line of a statement in fixed form
      character(len=*), intent(in) :: line
      goes_on_from = .false.
      if (len(line) < 7) return
      if (line(:5) == '' .and. scan(line(6:6), ' 0'//achar(9)) == 0) &
        goes_on_from = scan(line(6:6), line_mark//comment_mark) == 0
    end function goes_on_from

    ! The name of a macro can go on in the next line in fixed form
    subroutine join_name(line)
      character(len=:), allocatable, intent(inout) :: line
      integer :: first, last, k, n
      if (at == 0 .or. len(line) < 7) return
      if (scan(line(1:1), 'cC*!') > 0 .or. index(name_characters, line(len(line):)) == 0) return
      k = verify(line, name_characters, back=.true.) + 1
      if (k < 7 .or. scan(line(k:k), letters) == 0) return
      if (modulo(count([(scan(line(n:n), '''"') > 0, n = 1, k - 1)]), 2) > 0) return       ! in a text
      first = at
      last = at + index(source(at:)//newline, newline) - 2
      if (width > 0) last = min(last, first + width - 1)
      if (.not. goes_on_from(source(first:last))) return
      n = verify(source(first + 6:last)//' ', name_characters) - 1
      if (n == 0) return
      if (macro_with(line(k:)//source(first + 6:first + 5 + n)) == 0) return
      line = line//source(first + 6:first + 5 + n)
      taken = n
    end subroutine join_name

    ! In fixed form nothing counts behind the last column, and in a directive the number of the card there
    subroutine cut_line(first, last)
      integer, intent(in) :: first
      integer, intent(inout) :: last
      if (width <= 0 .or. last - first < width) return
      if (index(source(first:first + 6), achar(9)) > 0 .or. index(source(first:last), '/*') > 0) return
      if (source(first:first) == '#') then
        if (last - first /= 79 .or. width /= 72) return
        if (source(first + 71:first + 71) /= ' ' .or. verify(source(first + 72:last), '0123456789') > 0) return
      end if
      last = first + width - 1
    end subroutine cut_line

    ! The next line without comments, together with those that belong to it
    subroutine take_line(line)
      character(len=:), allocatable, intent(out) :: line
      integer :: first, last, i, k, start
      character(len=1) :: quote
      logical :: goes_on, is_text
      line = ''
      quote = ' '
      comment_lines = 0
      do
        call next_line(source, at, first, last)
        lines = lines + 1
        if (len(line) == 0) call cut_line(first, last)
        if (len(line) > 0) then                      ! a name can go on
          if (index(name_characters, line(len(line):)) == 0 .or. scan(source(first:min(first, last)), name_characters) == 0) &
            line = line//line_mark
        end if
        if (is_loose .and. len(line) == 0 .and. source(first:min(first, last)) /= '#') then
          if (is_comment(source(first:last)) .or. any(state /= 1)) then
            line = source(first:last)
            return
          end if
        end if
        call find_end(first, last, goes_on)
        i = first
        start = first
        do while (i <= last)
          if (quote /= ' ') then
            if (source(i:i) == '\') then
              i = i + 1
            else if (source(i:i) == quote) then
              quote = ' '
            end if
          else if (source(i:i) == '"' .or. source(i:i) == quote_mark) then
            quote = source(i:i)
          else if (source(i:min(i + 1, last)) == '/*') then
            line = line//source(start:i - 1)
            line = line//merge(' ', comment_mark, is_separate(line))
            is_text = line(1:1) /= '#'
            start = i + 2
            do
              k = index(source(start:last), '*/')
              if (k > 0) exit
              if (at == 0) call stop_at(now, number, 'unterminated comment')
              call next_line(source, at, first, last)
              lines = lines + 1
              if (is_text) line = line//line_mark
              if (.not. is_text) comment_lines = comment_lines + 1
              start = first
            end do
            start = start + k + 1
            if (first > i) call find_end(start, last, goes_on)         ! in another line than the beginning
            i = start - 1
          end if
          i = i + 1
        end do
        line = line//source(start:last)
        if (.not. goes_on) exit
      end do
    end subroutine take_line

    ! A comment in a directive is a blank, but nothing in the text of a macro
    logical function is_separate(line)
      character(len=*), intent(in) :: line
      integer :: first, last
      is_separate = line(1:min(1, len(line))) == '#'
      if (.not. is_separate) return
      first = 1 + verify(line(2:)//'?', blanks)
      last = end_of_name(line, first)
      if (line(first:last) /= 'define') return
      first = last + verify(line(last + 1:)//'?', blanks)
      is_separate = end_of_name(line, first) >= len(line)
    end function is_separate

    subroutine find_end(first, last, goes_on)        ! \ at the end: the next line belongs to it
      integer, intent(in) :: first
      integer, intent(inout) :: last
      logical, intent(out) :: goes_on
      integer :: k
      goes_on = .false.
      if (last < first) return
      if (source(last:last) == achar(13)) last = last - 1
      k = first - 1 + verify(source(first:last), blanks, back=.true.)
      if (k < first .or. at == 0) return
      goes_on = source(k:k) == '\'
      if (goes_on) last = k - 1
    end subroutine find_end

    logical function has_list_ahead()                ! the next character of the file is (
      integer :: k
      has_list_ahead = .false.
      if (at == 0) return
      k = verify(source(at:), blanks//newline)
      if (k > 0) has_list_ahead = source(at + k - 1:at + k - 1) == '('
    end function has_list_ahead

    logical function has_list_behind_mark()          ! the same behind &
      integer :: k
      has_list_behind_mark = .false.
      if (at == 0) return
      k = at + verify(source(at:), blanks//newline) - 1
      if (k < at) return
      if (source(k:k) == '&') k = k + verify(source(k + 1:), blanks)
      has_list_behind_mark = source(k:k) == '('
    end function has_list_behind_mark

    ! Replaces the names of macros. A list of arguments can go on in the next lines, but not in a directive
    subroutine replace(line, has_value)
      character(len=:), allocatable, intent(inout) :: line
      logical, intent(in) :: has_value               ! the line is a condition
      character(len=:), allocatable :: result, rest
      integer :: i, last, m, k, from
      character(len=1) :: quote
      if (.not. has_macro(line) .and. .not. has_value .and. scan(line, line_mark//comment_mark) == 0) return
      result = ''
      quote = ' '
      rest = line
      number_of_part = number + skipped
      i = 1
      from = 1                                       ! rest(from:i - 1) is not yet in result
      do while (i <= len(rest))
        if (rest(i:i) == end_mark) then
          result = result//rest(from:i - 1)
          call close_macro()
          from = i + 1
        else if (rest(i:i) == line_mark .or. rest(i:i) == comment_mark) then
          result = result//rest(from:i - 1)
          if (rest(i:i) == line_mark) number_of_part = number_of_part + 1
          from = i + 1
        else if (quote /= ' ') then
          if (rest(i:i) == '\') then
            if (rest(i + 1:min(i + 1, len(rest))) /= end_mark) i = i + 1
          else if (rest(i:i) == quote) then
            quote = ' '
          end if
        else if (rest(i:i) == '"' .or. rest(i:i) == quote_mark) then
          quote = rest(i:i)
        else
          if (is_loose) then                         ! 1e01 is no 1 and macro e01
            last = behind_number(rest, i)
            if (last > i) then
              i = last
              cycle
            end if
          end if
          if (is_loose .and. i > 1 .and. rest(i:i) == '_') then
            if (scan(rest(i - 1:i - 1), '0123456789.'//quote_mark) > 0) then         ! 1_k
              if (macro_with(rest(i:end_of_name(rest, i))) == 0) i = i + 1
            end if
          end if
          last = end_of_name(rest, i)
          if (last >= i) then
            m = macro_with(rest(i:last))
            if (has_value .and. rest(i:last) == 'defined') then
              result = result//rest(from:i - 1)
              result = result//merge(' 1 ', ' 0 ', is_defined_at(rest, last))
              from = last + 1
            else if (has_value .and. m == 0 .and. index(' __has_include __has_include_next ', ' '//rest(i:last)//' ') > 0) then
              result = result//rest(from:i - 1)
              result = result//merge(' 1 ', ' 0 ', has_include_at(rest, last))
              from = last + 1
            else if (m > 0) then
              k = last + 1
              if (macro(m)%arguments >= 0) call find_list(rest, k)
              if (is_loose .and. macro(m)%arguments > 0 .and. k > 0) then
                if (arguments_at(rest, k) > macro(m)%arguments) k = 0
              end if
              if (k > 0) then
                if (macro(m)%arguments < 0 .and. macro(m)%opened > 0 .or. macro(m)%opened > deepest) &
                  call stop_at(now, last_line(), 'detected recursion whilst expanding macro '''//macro(m)%name//'''')
                result = result//rest(from:i - 1)
                if (macro(m)%arguments >= 0) then    ! the texts that end between the name and the (
                  do last = last + 1, k
                    if (rest(last:last) == end_mark) call close_macro()
                  end do
                end if
                call open_text(m, rest, k)
                from = 1
                last = 0
              end if
            end if
            i = last
          end if
        end if
        i = i + 1
      end do
      line = result//rest(from:)
      if (open_count > 0) call stop_with('a macro is still open')
    end subroutine replace

    integer function arguments_at(rest, k)           ! as far as they stand in this line
      character(len=*), intent(in) :: rest
      integer, intent(in) :: k
      integer :: i, depth
      arguments_at = 1
      depth = 0
      do i = k, len(rest)
        if (rest(i:i) == '(') depth = depth + 1
        if (rest(i:i) == ')') depth = depth - 1
        if (rest(i:i) == ',' .and. depth == 1) arguments_at = arguments_at + 1
        if (depth == 0) return
      end do
    end function arguments_at

    integer function behind_number(rest, i)          ! i: no number begins there
      character(len=*), intent(in) :: rest
      integer, intent(in) :: i
      character(len=*), parameter :: digit = '0123456789'
      integer :: k, n
      behind_number = i
      if (i > len(rest)) return
      if (index(digit, rest(i:i)) == 0) return
      if (i > 1) then
        if (index(name_characters, rest(i - 1:i - 1)) > 0) return
      end if
      k = i + verify(rest(i:)//'?', digit//'.') - 1
      behind_number = k
      if (k >= len(rest)) return
      if (index('eEdDqQ', rest(k:k)) == 0) return
      n = k + 1
      if (scan(rest(n:n), '+-') > 0) n = n + 1
      if (n > len(rest)) return
      if (index(digit, rest(n:n)) > 0) behind_number = n + verify(rest(n:)//'?', digit) - 1
    end function behind_number

    subroutine cut_continuation(rest, more)          ! call a(x,& and the rest of the list in the next line
      character(len=:), allocatable, intent(inout) :: rest, more
      integer :: n
      if (.not. is_loose) return
      n = len_trim(rest)
      if (n == 0) return
      if (rest(n:n) /= '&') return
      rest = rest(:n - 1)
      more = adjustl(more)
      if (len(more) == 0) return
      if (more(1:1) == '&') more = more(2:)
    end subroutine cut_continuation

    logical function has_macro(line)
      character(len=*), intent(in) :: line
      integer :: i, last
      has_macro = .true.
      i = 1
      do while (i <= len(line))
        if (is_loose .and. i > 1 .and. line(i:i) == '_') then
          if (scan(line(i - 1:i - 1), '0123456789.'//quote_mark) > 0) i = i + 1
        end if
        last = end_of_name(line, i)
        if (last >= i) then
          if (macro_with(line(i:last)) > 0) return
          i = last
        end if
        i = i + 1
      end do
      has_macro = .false.
    end function has_macro

    subroutine find_list(rest, k)      ! k: behind the name, then place of (, 0: there is none
      character(len=:), allocatable, intent(inout) :: rest
      integer, intent(inout) :: k
      character(len=:), allocatable :: more
      do
        do while (k <= len(rest))
          if (index(blanks//end_mark, rest(k:k)) == 0) exit
          k = k + 1
        end do
        if (is_loose .and. k == len_trim(rest) .and. .not. in_directive) then
          if (rest(k:k) == '&' .and. has_list_behind_mark()) rest = rest(:k - 1)           ! the name, & and the list in the next line
        end if
        if (k <= len(rest)) exit
        if (in_directive .or. .not. (has_list_ahead() .or. is_loose .and. has_list_behind_mark())) then
          k = 0
          return
        end if
        call take_line(more)
        number_of_part = last_line()
        if (is_loose) then
          more = adjustl(more)
          if (index(more, '&') == 1) more = more(2:)
        end if
        rest = rest//' '//more
      end do
      if (rest(k:k) /= '(') k = 0
    end subroutine find_list

    ! Puts the text of macro m in front of what follows it. k: the (, or behind the name
    subroutine open_text(m, rest, k)
      integer, intent(in) :: m, k
      character(len=:), allocatable, intent(inout) :: rest
      type(text), allocatable :: argument(:)
      character(len=:), allocatable :: body, more, value
      integer, allocatable :: larger(:)
      integer :: i, depth, at_body, a
      character(len=1) :: quote
      i = k
      if (macro(m)%special > 0) then
        body = special_text(macro(m)%special)
      else
        body = macro(m)%body
      end if
      if (macro(m)%arguments >= 0) then
        allocate (argument(0))
        value = ''
        depth = 1
        quote = ' '
        i = k + 1
        do
          if (i > len(rest)) then
            if (at == 0 .or. in_directive) &
              call stop_at(now, last_line(), 'unterminated argument list invoking macro '''//macro(m)%name//'''')
            call take_line(more)
            number_of_part = last_line()
            call cut_continuation(value, more)
            rest = rest//' '//more
          end if
          if (i > len(rest)) cycle
          if (rest(i:i) == end_mark) then
            call close_macro()
            i = i + 1
            cycle
          end if
          if (rest(i:i) == line_mark) then
            number_of_part = number_of_part + 1
            i = i + 1
            cycle
          end if
          if (quote /= ' ') then
            if (rest(i:i) == '\' .and. i < len(rest)) then
              value = value//rest(i:i)
              i = i + 1
            else if (rest(i:i) == quote) then
              quote = ' '
            end if
          else if (rest(i:i) == '"' .or. rest(i:i) == quote_mark) then
            quote = rest(i:i)
          else if (rest(i:i) == '(') then
            depth = depth + 1
          else if (rest(i:i) == ')') then
            depth = depth - 1
            if (depth == 0) exit
          else if (rest(i:i) == ',' .and. depth == 1) then
            argument = [argument, text(value)]
            value = ''
            i = i + 1
            cycle
          end if
          value = value//rest(i:i)
          i = i + 1
        end do
        if (size(argument) > 0 .or. len(value) > 0 .or. macro(m)%arguments == 1) argument = [argument, text(value)]
        if (macro(m)%arguments == 0 .and. size(argument) == 1 .and. len_trim(value) == 0) argument = argument(:0)
        if (size(argument) /= macro(m)%arguments) call stop_at(now, last_line(), 'macro '''//macro(m)%name//''' has '// &
          number_text(size(argument))//' arguments instead of '//number_text(macro(m)%arguments))
        i = i + 1
        more = ''
        at_body = 1
        do
          a = index(body(at_body:), argument_mark)
          if (a == 0) exit
          more = more//body(at_body:at_body + a - 2)
          at_body = at_body + a + 2
          value = argument(64*(iachar(body(at_body - 2:at_body - 2)) - 32) + iachar(body(at_body - 1:at_body - 1)) - 32)%s
          if (is_loose .and. len(more) > 0) then     ! #x is the text of the argument
            if (more(len(more):) == '#' .and. more(max(len(more) - 1, 1):) /= '##') then
              more = more(:len(more) - 1)
              value = in_quotes(trimmed(value))
            end if
          end if
          more = more//value
        end do
        body = more//body(at_body:)
      end if
      rest = body//end_mark//rest(i:)
      macro(m)%opened = macro(m)%opened + 1
      if (open_count == size(opened)) then
        allocate (larger(2*open_count))
        larger(:open_count) = opened
        call move_alloc(larger, opened)
      end if
      open_count = open_count + 1
      opened(open_count) = m
    end subroutine open_text

    subroutine close_macro()
      macro(opened(open_count))%opened = macro(opened(open_count))%opened - 1
      open_count = open_count - 1
    end subroutine close_macro

    function special_text(k) result(s)
      integer, intent(in) :: k
      character(len=:), allocatable :: s
      character(len=*), parameter :: month(12) = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', &
        'Dec']
      character(len=2) :: day, part(3)
      integer :: date(8), values(13), i
      call date_and_time(values=date)
      write (day, '(i2)') date(3)
      do i = 1, 3
        write (part(i), '(i2.2)') date(4 + i)
      end do
      s = ''
      select case (trim(special_name(k)))
      case ('__LINE__')
        s = number_text(number_of_part)
      case ('__FILE__')
        s = in_quotes(now)
      case ('__BASE_FILE__')
        s = in_quotes(main_name)
      case ('__DATE__')
        s = '"'//month(date(2))//' '//day//' '//number_text(date(1))//'"'
      case ('__TIME__')
        s = '"'//part(1)//':'//part(2)//':'//part(3)//'"'
      case ('__TIMESTAMP__')
        call stat(own_name, values)
        s = '"'//ctime(values(10))//'"'
      case ('__COUNTER__')
        s = number_text(counter)
        counter = counter + 1
      case ('__INCLUDE_LEVEL__')
        s = number_text(depth)
      end select
    end function special_text

    ! Of defined NAME and defined(NAME) behind rest(:last), last: the end of the whole
    logical function is_defined_at(rest, last)
      character(len=*), intent(in) :: rest
      integer, intent(inout) :: last
      integer :: first
      logical :: has_parenthesis
      first = last + verify(rest(last + 1:)//'?', blanks)
      has_parenthesis = rest(first:min(first, len(rest))) == '('
      if (has_parenthesis) first = first + verify(rest(first + 1:)//'?', blanks)
      last = end_of_name(rest, first)
      if (last < first) call stop_at(now, last_line(), 'operator "defined" requires an identifier')
      is_defined_at = is_defined(rest(first:last))
      if (.not. has_parenthesis) return
      last = last + verify(rest(last + 1:)//'?', blanks)
      if (rest(last:min(last, len(rest))) /= ')') call stop_at(now, last_line(), 'missing '')'' after "defined"')
    end function is_defined_at

    logical function has_include_at(rest, last)
      character(len=*), intent(in) :: rest
      integer, intent(inout) :: last
      character(len=:), allocatable :: path, content, operand
      integer :: first
      first = last + index(rest(last + 1:), '(')
      last = first + index(rest(first + 1:), ')')
      operand = ''
      if (last > first) operand = trimmed(rest(first + 1:last - 1))
      if (len(operand) < 3) call stop_at(now, last_line(), 'operator "__has_include" requires a header-name')
      call find_include(operand(2:len(operand) - 1), operand(1:1) == '"', path, content)
      has_include_at = path /= ''
    end function has_include_at

    subroutine find_include(name, is_beside, path, content)            ! path: empty if there is none
      character(len=*), intent(in) :: name
      logical, intent(in) :: is_beside               ! looks first where the file is
      character(len=:), allocatable, intent(out) :: path, content
      logical :: is_there
      integer :: i
      path = name
      is_there = .false.
      if (is_beside .or. name(1:1) == '/') then
        if (name(1:1) /= '/') path = folder_of(own_name)//name
        call read_file(path, content, is_there)
      end if
      do i = 1, size(folders)
        if (is_there .or. name(1:1) == '/') exit
        path = folders(i)%s//'/'//name
        call read_file(path, content, is_there)
      end do
      if (.not. is_there) path = ''
    end subroutine find_include

    ! ------ Directives

    subroutine obey(line)                            ! line: behind the #
      character(len=*), intent(in) :: line
      character(len=:), allocatable :: rest, word
      logical :: counts
      integer :: first, last, line_of_it
      counts = all(state == 1)
      first = verify(line//'?', blanks)
      last = end_of_name(line, first)
      if (last < first) then
        if (.not. counts .or. first > len(line)) return
        if (scan(line(first:first), '0123456789') == 0 .and. is_loose) return
        if (scan(line(first:first), '0123456789') == 0) call stop_at(now, number, 'invalid preprocessing directive')
        call set_place(line(first:))                 ! # 12 "file"
        return
      end if
      word = line(first:last)
      rest = trimmed(line(last + 1:))
      skipped = comment_lines
      do first = 1, last + verify(line(last + 1:)//'?', blanks) - 1
        if (line(first:first) == line_mark) skipped = skipped + 1
      end do
      line_of_it = number
      in_directive = .true.
      select case (word)
      case ('if', 'ifdef', 'ifndef')
        state = [state, merge(0, -1, counts)]
        begun = [begun, number]
        has_else = [has_else, .false.]
        if (counts) state(size(state)) = merge(1, 0, is_true(word, rest))
      case ('elif', 'elifdef', 'elifndef')
        call check_begun(word)
        if (has_else(size(state))) call stop_at(now, number, '#'//word//' after #else')
        if (state(size(state)) /= 0) then
          state(size(state)) = -1
        else
          state(size(state)) = merge(1, 0, is_true(word(3:), rest))
        end if
      case ('else')
        call check_begun(word)
        if (has_else(size(state))) call stop_at(now, number, '#else after #else')
        has_else(size(state)) = .true.
        state(size(state)) = merge(1, -1, state(size(state)) == 0)
      case ('endif')
        call check_begun(word)
        state = state(:size(state) - 1)
        begun = begun(:size(begun) - 1)
        has_else = has_else(:size(has_else) - 1)
      case ('define')
        if (counts) call define_from(line(last + 1:), now, number)
      case ('undef')
        if (counts) then
          if (end_of_name(rest, 1) == 0) call stop_at(now, number, 'no macro name given in #undef')
          call forget(rest(:end_of_name(rest, 1)))
        end if
      case ('include', 'include_next')
        if (counts) call include_file(rest)
      case ('line')
        if (counts) then
          call replace(rest, .false.)
          call set_place(rest)
        end if
      case ('error')
        if (counts) call stop_at(now, number, '#error '//rest)
      case ('warning')
        if (counts) write (error_unit, '(a)') now//':'//number_text(number)//':1: warning: #warning '//rest
      case ('pragma', 'ident', 'sccs')
        if (counts) then
          if (word == 'pragma') call replace(rest, .false.)
          call put('#'//word//' '//rest)
        end if
      case ('assert', 'unassert')
      case default
        if (counts) call stop_at(now, line_of_it, 'invalid preprocessing directive #'//word)
      end select
      in_directive = .false.
      skipped = 0
    end subroutine obey

    subroutine check_begun(word)
      character(len=*), intent(in) :: word
      if (size(state) == 0) call stop_at(now, number, '#'//word//' without #if')
    end subroutine check_begun

    logical function is_true(word, condition)        ! word: if, ifdef or ifndef
      character(len=*), intent(in) :: word, condition
      character(len=:), allocatable :: line, mistake
      integer(int64) :: value
      if (word == 'if') then
        line = condition
        if (line == '') call stop_at(now, number, '#if with no expression')
        call replace(line, .true.)
        call find_value(line, value, mistake)
        if (mistake /= '') call stop_at(now, number, mistake)
        is_true = value /= 0
      else
        if (end_of_name(condition, 1) == 0) call stop_at(now, number, 'no macro name given in #'//word)
        is_true = is_defined(condition(:end_of_name(condition, 1))) .eqv. word == 'ifdef'
      end if
    end function is_true

    subroutine set_place(s)                          ! the next line gets this number and perhaps another file
      character(len=*), intent(in) :: s
      integer :: status, digits, last
      digits = verify(s//'?', '0123456789') - 1
      status = 1
      if (is_loose .and. digits == 0) return
      if (digits > 0) read (s(:digits), *, iostat=status) number
      if (status /= 0) call stop_at(now, number, '"'//s//'" after #line is not a positive integer')
      last = digits + verify(s(digits + 1:)//'?', blanks)
      if (s(last:min(last, len(s))) == '"') then
        now = name_in_quotes(s(last + 1:))
      else if (last <= len(s)) then
        call stop_at(now, number, '"'//s(last:)//'" is not a valid filename')
      end if
      lines = 0
      call put_place(number, now, '')
    end subroutine set_place

    subroutine include_file(operand)
      character(len=*), intent(in) :: operand
      character(len=:), allocatable :: s, path, content
      integer :: last
      s = operand
      if (scan(s(:min(1, len(s))), '"<') == 0) call replace(s, .false.)
      s = trimmed(s)
      last = 0
      if (len(s) > 2) last = index(s(2:), merge('>', '"', s(1:1) == '<'))
      if (last < 2 .or. scan(s(:min(1, len(s))), '"<') == 0) &
        call stop_at(now, number, '#include expects "FILENAME" or <FILENAME>')
      call find_include(s(2:last), s(1:1) == '"', path, content)
      if (path == '') call stop_at(now, number, s(2:last)//': No such file or directory')
      if (depth == 200) call stop_at(now, number, '#include nested depth 200 exceeds maximum of 200')
      in_directive = .false.
      call read_lines(path, content, depth + 1)
      call put_place(number, now, ' 2')
    end subroutine include_file

  end subroutine read_lines

  function name_in_quotes(s) result(name)            ! up to the ", with \", \\, \n and \012 as in C
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: name
    integer :: i, k, code
    name = ''
    i = 1
    do while (i <= len(s))
      if (s(i:i) == '"') exit
      if (s(i:i) == '\' .and. i < len(s)) then
        i = i + 1
        code = iachar(s(i:i))
        k = index('abtnvfr', s(i:i))
        if (k > 0) code = 6 + k
        if (s(i:i) >= '0' .and. s(i:i) <= '7') then
          code = 0
          do k = i, min(i + 2, len(s))
            if (s(k:k) < '0' .or. s(k:k) > '7') exit
            code = 8*code + iachar(s(k:k)) - 48
          end do
          i = k - 1
        end if
        if (s(i:i) == 'x') then
          code = 0
          do while (i < len(s))
            if (digit_value(s(i + 1:i + 1)) > 15) exit
            code = modulo(16*code + digit_value(s(i + 1:i + 1)), 256)
            i = i + 1
          end do
        end if
        if (s(i:i) == 'u' .or. s(i:i) == 'U') then   ! a letter by its number, as UTF-8
          k = i + merge(4, 8, s(i:i) == 'u')
          if (k > len(s)) exit
          code = 0
          do i = i + 1, k
            code = 16*code + mod(digit_value(s(i:i)), 16)
          end do
          i = k
          if (code > 65535) name = name//char(240 + code/262144)
          if (code > 2047) name = name//char(merge(128 + mod(code/4096, 64), 224 + code/4096, code > 65535))
          if (code > 127) then
            name = name//char(merge(128 + mod(code/64, 64), 192 + code/64, code > 2047))
            code = 128 + mod(code, 64)
          end if
        end if
        if (code == 0) exit
        name = name//char(modulo(code, 256))
      else
        name = name//s(i:i)
      end if
      i = i + 1
    end do
  end function name_in_quotes

  function in_quotes(name) result(s)                 ! the reverse
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: s
    integer :: i
    s = '"'
    do i = 1, len(name)
      if (name(i:i) == '"' .or. name(i:i) == '\') s = s//'\'
      if (name(i:i) == newline) then
        s = s//'\n'
      else
        s = s//name(i:i)
      end if
    end do
    s = s//'"'
  end function in_quotes

  logical function is_defined(name)
    character(len=*), intent(in) :: name
    is_defined = macro_with(name) > 0 .or. name == '__has_include' .or. name == '__has_include_next'
  end function is_defined

end module preprocessor
