! The preprocessor of C (N1570, 6.10). It turns a file into one list of tokens without macros and directives.
!
! The input is a stack of sources. Each source is a part of the array pool: a file, the text of a macro or an argument. Lists made for
! a macro stand at the end of the pool and disappear with their source. A macro is closed while its own text is read, and its name
! found there is never replaced again.
module c_preprocessor
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_decimal
  use names, only: enter_name, enter_text, put_name
  use c_words, only: words, p_open, p_close, p_comma, p_colon, p_question, p_dots, p_not, p_complement, p_hash, p_paste, &
                     p_times, p_divide, p_modulo, p_plus, p_minus, p_left, p_right, p_less, p_greater, p_less_equal, &
                     p_greater_equal, p_equal, p_not_equal, p_and, p_xor, p_or, p_both, p_either, w_else, w_if, w_define, &
                     w_undef, w_include, w_ifdef, w_ifndef, w_elif, w_endif, w_error, w_line, w_pragma, w_warning, &
                     w_include_next, w_defined, w_line_number, w_file_name, w_arguments, order_of
  use c_files, only: file_count, file_name, file_with_name, other_name
  use c_tokens, only: token, pool, pool_top, put_token, read_file, token_of_text, stop_with, stop_with_name, k_end, k_name, &
                      k_number, k_character, k_text, k_symbol, message_file, message_line
  use c_numbers, only: read_integer, read_character, sum_of, difference_of, product_of, is_below, quotient_of, shifted_right
  use ir, only: t_u32, t_u64
  implicit none
  private
  public :: open_preprocessor, folders, add_folder, define_text, preprocess, tokens, token_count

  type(token), allocatable :: tokens(:)              ! the output, and lists of arguments behind it for a short time
  integer :: token_count

  integer, parameter :: macro_limit = 60000, parameter_limit = 200000
  integer :: macros
  integer :: macro_name(macro_limit), macro_first(macro_limit), macro_last(macro_limit)
  integer :: macro_parameters(macro_limit)           ! their number, -1 for a macro without ( )
  integer :: macro_parameter(macro_limit)            ! place of the first one in parameter_name
  logical :: macro_open(macro_limit), macro_variable(macro_limit)
  logical :: macro_joins(macro_limit)                ! there is ## in a macro without ( )
  integer :: parameters, parameter_name(parameter_limit)
  integer, allocatable :: macro_of(:)                ! of a name, 0 if there is none

  integer, parameter :: source_limit = 4000
  integer :: sources
  integer :: source_at(source_limit), source_last(source_limit), source_top(source_limit)
  integer :: source_kind(source_limit)               ! see below
  integer :: source_macro(source_limit)              ! or number of the file
  integer :: source_folder(source_limit), source_conditions(source_limit)
  integer, parameter :: s_file = 1, s_macro = 2, s_part = 3     ! a part does not end by itself

  integer, parameter :: condition_limit = 1000
  integer :: conditions
  integer :: condition_state(condition_limit)        ! 1: this group is read, 0: a later one can be, -1: none any more

  integer, parameter :: folder_limit = 100
  integer :: folders, folder(folder_limit)
  integer :: file_tokens(40000), file_tokens_end(40000)          ! 0: not yet read
  type(buffer) :: line_text
  integer :: value_at, value_end                     ! of an expression in tokens

contains

  subroutine open_preprocessor()
    integer :: i
    allocate (tokens(1000000), macro_of(200000))
    do i = 1, size(macro_of)
      macro_of(i) = 0
    end do
    do i = 1, file_count
      file_tokens(i) = 0
    end do
    call open_buffer(line_text, 1000)
    macros = 0
    parameters = 0
    folders = 0
    sources = 0
    conditions = 0
    token_count = 0
  end subroutine open_preprocessor

  subroutine add_folder(name)                        ! where <...> is looked for
    integer, intent(in) :: name
    if (folders == folder_limit) call stop_with('too many folders')
    folders = folders + 1
    folder(folders) = name
  end subroutine add_folder

  subroutine put_output(t)
    type(token), intent(in) :: t
    type(token), allocatable :: larger(:)
    integer :: i
    if (token_count == size(tokens)) then
      allocate (larger(2*token_count))
      do i = 1, token_count
        larger(i) = tokens(i)
      end do
      call move_alloc(larger, tokens)
    end if
    token_count = token_count + 1
    tokens(token_count) = t
  end subroutine put_output

  ! ------ Macros

  function macro_with_name(name) result(m)
    integer, intent(in) :: name
    integer :: m
    m = 0
    if (name <= size(macro_of)) m = macro_of(name)
  end function macro_with_name

  subroutine set_macro(name, m)
    integer, intent(in) :: name, m
    integer, allocatable :: larger(:)
    integer :: i
    if (name > size(macro_of)) then
      allocate (larger(2*name))
      do i = 1, size(larger)
        larger(i) = 0
      end do
      do i = 1, size(macro_of)
        larger(i) = macro_of(i)
      end do
      call move_alloc(larger, macro_of)
    end if
    macro_of(name) = m
  end subroutine set_macro

  subroutine new_macro(name, first, last)
    integer, intent(in) :: name, first, last
    integer :: i
    if (macros == macro_limit) call stop_with('too many macros')
    macros = macros + 1
    macro_name(macros) = name
    macro_first(macros) = first
    macro_last(macros) = last
    macro_parameters(macros) = -1
    macro_parameter(macros) = parameters + 1
    macro_open(macros) = .true.
    macro_variable(macros) = .false.
    macro_joins(macros) = .false.
    do i = first, last
      if (is_paste(macros, i)) macro_joins(macros) = .true.
    end do
    call set_macro(name, macros)
  end subroutine new_macro

  subroutine define_text(name, text)                 ! a macro from the list of commands, with one token or none
    integer, intent(in) :: name
    character(len=1), intent(in) :: text(:)
    type(token) :: t
    t%file = 0
    t%line = 0
    t%space = .true.
    t%first = .false.
    t%fixed = .false.
    if (size(text) > 0) then
      call token_of_text(text, t)
      if (text(1) == '"') t%kind = k_text
      call put_token(t)
      call new_macro(name, pool_top, pool_top)
    else
      call new_macro(name, 1, 0)
    end if
  end subroutine define_text

  subroutine define(at, last)                        ! # define NAME ... in the pool, at = place of the name
    integer, intent(in) :: at, last
    integer :: i, name
    if (at > last) call stop_with('#define without a name')
    if (pool(at)%kind /= k_name) call stop_with('#define without a name')
    name = pool(at)%value
    call new_macro(name, at + 1, last)
    if (at == last) return
    if (pool(at + 1)%value /= p_open .or. pool(at + 1)%kind /= k_symbol .or. pool(at + 1)%space) return
    macro_parameters(macros) = 0
    i = at + 2
    do
      if (i > last) call stop_with_name('parameters without end in macro', name)
      if (pool(i)%value == p_close) exit
      if (pool(i)%value /= p_comma) then
        if (parameters == parameter_limit) call stop_with('too many parameters of macros')
        if (pool(i)%value == p_dots) then
          macro_variable(macros) = .true.
          if (i > at + 2 .and. pool(i - 1)%value /= p_comma) then       ! NAME... of GNU
            i = i + 1
            cycle
          end if
        end if
        parameters = parameters + 1
        parameter_name(parameters) = pool(i)%value
        if (pool(i)%value == p_dots) parameter_name(parameters) = w_arguments
        macro_parameters(macros) = macro_parameters(macros) + 1
      end if
      i = i + 1
    end do
    macro_first(macros) = i + 1
  end subroutine define

  ! ------ Sources

  subroutine open_source(first, last, kind, macro)
    integer, intent(in) :: first, last, kind, macro
    if (sources == source_limit) call stop_with('macros or files too deep')
    sources = sources + 1
    source_at(sources) = first
    source_last(sources) = last
    source_kind(sources) = kind
    source_macro(sources) = macro
    source_top(sources) = pool_top
    source_folder(sources) = 0
    source_conditions(sources) = conditions
  end subroutine open_source

  subroutine close_source()
    if (source_kind(sources) == s_macro) then
      macro_open(source_macro(sources)) = .true.
      pool_top = source_top(sources)
    end if
    if (source_kind(sources) == s_file) then
      if (conditions /= source_conditions(sources)) call stop_with('#if without #endif')
    end if
    sources = sources - 1
  end subroutine close_source

  subroutine open_file(f, place)                     ! place: folder where it was found, for include_next
    integer, intent(in) :: f, place
    integer :: first, last
    if (file_tokens(f) == 0) then
      call read_file(f, first, last)
      file_tokens(f) = first
      file_tokens_end(f) = last
    end if
    call open_source(file_tokens(f), file_tokens_end(f), s_file, f)
    source_folder(sources) = place
  end subroutine open_file

  ! The next token, without looking for macros. Directives are obeyed
  recursive subroutine next_raw(t)
    type(token), intent(out) :: t
    call clear_token(t)
    do while (sources > 0)
      if (source_at(sources) > source_last(sources)) then
        if (source_kind(sources) == s_part) return
        call close_source()
        cycle
      end if
      t = pool(source_at(sources))
      source_at(sources) = source_at(sources) + 1
      if (source_kind(sources) == s_file) then
        message_file = t%file
        message_line = t%line
        if (t%first .and. t%value == p_hash .and. t%kind == k_symbol) then
          call obey()
          call clear_token(t)
          cycle
        end if
      else
        t%file = message_file
        t%line = message_line
      end if
      return
    end do
  end subroutine next_raw

  subroutine clear_token(t)
    type(token), intent(out) :: t
    t%kind = k_end
    t%value = 0
    t%file = message_file
    t%line = message_line
    t%space = .false.
    t%first = .false.
    t%fixed = .false.
  end subroutine clear_token

  ! The next token after replacing macros
  recursive subroutine next_token(t)
    type(token), intent(out) :: t
    integer :: m, top, none(1)
    none(1) = 0
    do
      call next_raw(t)
      if (t%kind /= k_name .or. t%fixed) return
      m = macro_with_name(t%value)
      if (m == 0) then
        if (t%value == w_line_number .or. t%value == w_file_name) call place_token(t)
        return
      end if
      if (.not. macro_open(m)) then
        t%fixed = .true.
        return
      end if
      if (macro_parameters(m) >= 0) then
        if (.not. parenthesis_follows()) return
        call replace_with_arguments(m)
      else if (macro_joins(m)) then
        top = pool_top
        call substitute(m, none, none, none, none)
        call open_macro(m, top + 1, pool_top, top)
      else
        call open_macro(m, macro_first(m), macro_last(m), pool_top)
      end if
    end do
  end subroutine next_token

  subroutine open_macro(m, first, last, top)
    integer, intent(in) :: m, first, last, top
    call open_source(first, last, s_macro, m)
    source_top(sources) = top
    macro_open(m) = .false.
  end subroutine open_macro

  function parenthesis_follows() result(r)
    logical :: r
    integer :: s
    r = .false.
    do s = sources, 1, -1
      if (source_at(s) <= source_last(s)) then
        r = pool(source_at(s))%value == p_open .and. pool(source_at(s))%kind == k_symbol
        return
      end if
      if (source_kind(s) == s_part) return
    end do
  end function parenthesis_follows

  subroutine place_token(t)                          ! __LINE__, __FILE__
    type(token), intent(inout) :: t
    integer :: number
    line_text%length = 0
    if (t%value == w_line_number) then
      call put_decimal(line_text, int(message_line, int64))
      t%kind = k_number
    else
      call put_byte_to(line_text, 34)
      if (message_file > 0) call put_name(line_text, words, file_name(message_file))
      call put_byte_to(line_text, 34)
      t%kind = k_text
    end if
    call enter_name(words, line_text%c(1:line_text%length), number)
    t%value = number
  end subroutine place_token

  recursive subroutine replace_with_arguments(m)
    integer, intent(in) :: m
    integer, parameter :: most = 130
    integer :: first(most), last(most), full_first(most), full_last(most)
    integer :: count, depth, top, i, k, start, base
    type(token) :: t
    logical :: more
    base = token_count
    call next_raw(t)                                 ! (
    ! The arguments as they are written, first kept in tokens, because directives and other sources use the end of the pool
    count = 1
    first(1) = base + 1
    depth = 0
    do
      call next_raw(t)
      if (t%kind == k_end) call stop_with_name('arguments without end for macro', macro_name(m))
      if (t%kind == k_symbol) then
        if (t%value == p_open) depth = depth + 1
        if (t%value == p_close) then
          if (depth == 0) exit
          depth = depth - 1
        end if
        if (t%value == p_comma .and. depth == 0) then
          if (.not. (macro_variable(m) .and. count == macro_parameters(m))) then
            last(count) = token_count
            if (count == most) call stop_with_name('too many arguments for macro', macro_name(m))
            count = count + 1
            first(count) = token_count + 1
            cycle
          end if
        end if
      end if
      if (t%first) t%space = .true.
      t%first = .false.
      call put_output(t)
    end do
    last(count) = token_count
    if (macro_parameters(m) == 0 .and. count == 1 .and. last(1) < first(1)) count = 0
    if (macro_variable(m) .and. count == macro_parameters(m) - 1) then
      count = count + 1
      first(count) = token_count + 1
      last(count) = token_count
    end if
    if (count /= macro_parameters(m)) call stop_with_name('wrong number of arguments for macro', macro_name(m))
    ! The arguments with their macros replaced, behind them
    do k = 1, count
      full_first(k) = token_count + 1
      more = .false.
      do i = first(k), last(k)
        if (tokens(i)%kind == k_name) more = .true.
      end do
      if (more) then
        top = pool_top
        do i = first(k), last(k)
          call put_token(tokens(i))
        end do
        call open_source(top + 1, pool_top, s_part, 0)
        do
          call next_token(t)
          if (t%kind == k_end) exit
          call put_output(t)
        end do
        sources = sources - 1
        pool_top = top
      else
        full_first(k) = first(k)
      end if
      full_last(k) = token_count
      if (.not. more) full_last(k) = last(k)
    end do
    start = pool_top
    call substitute(m, first, last, full_first, full_last)
    token_count = base
    call open_macro(m, start + 1, pool_top, start)
  end subroutine replace_with_arguments

  function parameter_at(m, i) result(p)              ! number of the parameter that token i of the pool names, or 0
    integer, intent(in) :: m, i
    integer :: p
    p = 0
    if (pool(i)%kind /= k_name) return
    do p = macro_parameters(m), 1, -1
      if (parameter_name(macro_parameter(m) + p - 1) == pool(i)%value) return
    end do
    p = 0
  end function parameter_at

  function is_paste(m, i) result(r)
    integer, intent(in) :: m, i
    logical :: r
    r = .false.
    if (i < macro_first(m) .or. i > macro_last(m)) return
    r = pool(i)%kind == k_symbol .and. pool(i)%value == p_paste
  end function is_paste

  subroutine substitute(m, first, last, full_first, full_last)   ! puts the text of the macro behind the pool
    integer, intent(in) :: m, first(:), last(:), full_first(:), full_last(:)
    integer :: i, k, p, from, to, top
    logical :: join, nothing
    type(token) :: t
    top = pool_top
    i = macro_first(m)
    join = .false.                                   ! ## stands before
    nothing = .false.                                ! and before that an empty argument
    do while (i <= macro_last(m))
      if (is_paste(m, i)) then
        join = .not. nothing
        nothing = .false.
        i = i + 1
        cycle
      end if
      t = pool(i)
      if (t%kind == k_symbol .and. t%value == p_hash .and. i < macro_last(m)) then
        p = parameter_at(m, i + 1)
        if (p > 0) then
          call text_of_argument(first(p), last(p), t)
          call put_joined(t, join, top)
          join = .false.
          i = i + 2
          cycle
        end if
      end if
      p = parameter_at(m, i)
      if (p == 0) then
        if (t%first) t%space = .true.
        t%first = .false.
        call put_joined(t, join, top)
      else
        from = full_first(p)
        to = full_last(p)
        if (join .or. is_paste(m, i + 1)) then       ! operands of ## are taken as they are
          from = first(p)
          to = last(p)
        end if
        if (join .and. to < from .and. macro_variable(m) .and. p == macro_parameters(m) .and. pool_top > top) then
          if (pool(pool_top)%value == p_comma .and. pool(pool_top)%kind == k_symbol) pool_top = pool_top - 1    ! , ## of GNU
        end if
        if (join .and. macro_variable(m) .and. p == macro_parameters(m) .and. pool_top > top) then
          if (pool(pool_top)%value == p_comma .and. pool(pool_top)%kind == k_symbol) join = .false.
        end if
        nothing = to < from .and. .not. join
        do k = from, to
          t = tokens(k)
          if (k == from) t%space = pool(i)%space
          call put_joined(t, join, top)
          join = .false.
        end do
      end if
      join = .false.
      i = i + 1
    end do
  end subroutine substitute

  subroutine put_joined(t, join, top)
    type(token), intent(in) :: t
    logical, intent(in) :: join
    integer, intent(in) :: top
    type(token) :: both
    if (.not. join .or. pool_top == top) then
      call put_token(t)
      return
    end if
    line_text%length = 0
    call put_name(line_text, words, pool(pool_top)%value)
    call put_name(line_text, words, t%value)
    both = pool(pool_top)
    both%fixed = .false.
    call token_of_text(line_text%c(1:line_text%length), both)
    if (pool(pool_top)%kind == k_name .and. (t%kind == k_text .or. t%kind == k_character)) both%kind = t%kind     ! L ## "text"
    pool(pool_top) = both
  end subroutine put_joined

  subroutine text_of_argument(first, last, t)        ! # argument
    integer, intent(in) :: first, last
    type(token), intent(inout) :: t
    integer :: i, k, from, to, number
    line_text%length = 0
    call put_byte_to(line_text, 34)
    do i = first, last
      if (i > first .and. tokens(i)%space) call put_byte_to(line_text, 32)
      from = words%first(tokens(i)%value)
      to = words%first(tokens(i)%value + 1) - 1
      do k = from, to
        if (tokens(i)%kind == k_text .or. tokens(i)%kind == k_character) then
          if (words%text%c(k) == '"' .or. words%text%c(k) == '\') call put_byte_to(line_text, 92)
        end if
        call put_byte_to(line_text, ichar(words%text%c(k)))
      end do
    end do
    call put_byte_to(line_text, 34)
    call enter_name(words, line_text%c(1:line_text%length), number)
    t%kind = k_text
    t%value = number
    t%first = .false.
  end subroutine text_of_argument

  ! ------ Directives

  recursive subroutine obey()                        ! behind # in a file
    integer :: s, at, last, name
    s = sources
    at = source_at(s)
    last = at - 1
    do while (last < source_last(s))
      if (pool(last + 1)%first) exit
      last = last + 1
    end do
    source_at(s) = last + 1
    if (last < at) return
    name = pool(at)%value
    select case (name)
    case (w_define)
      call define(at + 1, last)
    case (w_undef)
      if (at < last) call set_macro(pool(at + 1)%value, 0)
    case (w_include, w_include_next)
      call include_file(at + 1, last, name == w_include_next)
    case (w_ifdef, w_ifndef)
      if (at == last) call stop_with('#ifdef without a name')
      call open_condition((macro_with_name(pool(at + 1)%value) > 0) .eqv. (name == w_ifdef))
    case (w_if)
      call open_condition(condition_value(at + 1, last))
    case (w_elif, w_else)
      if (conditions == source_conditions(s)) call stop_with('#else without #if')
      condition_state(conditions) = -1
      call skip_group()
    case (w_endif)
      if (conditions == source_conditions(s)) call stop_with('#endif without #if')
      conditions = conditions - 1
    case (w_error)
      call stop_with('#error')
    case (w_line)
      if (at < last) call change_line(at + 1, last, source_last(s))
    case (w_pragma, w_warning)
    case default
      if (pool(at)%kind /= k_number) call stop_with_name('unknown directive', name)
      call change_line(at, last, source_last(s))
    end select
  end subroutine obey

  subroutine change_line(at, last, end_of_file)      ! #line NUMBER "FILE": place of the next line for messages and __LINE__
    integer, intent(in) :: at, last, end_of_file
    integer :: number, i, f, shift, name
    if (pool(at)%kind /= k_number) call stop_with('#line without a number')
    if (pool(at)%fixed) return                       ! the tokens stay for the next #include and are changed already
    pool(at)%fixed = .true.
    number = 0
    do i = words%first(pool(at)%value), words%first(pool(at)%value + 1) - 1
      if (words%text%c(i) < '0' .or. words%text%c(i) > '9' .or. number > 200000000) call stop_with('#line without a number')
      number = 10*number + ichar(words%text%c(i)) - 48
    end do
    f = 0
    if (at < last) then
      if (pool(at + 1)%kind /= k_text) call stop_with('#line without a name')
      line_text%length = 0
      do i = words%first(pool(at + 1)%value) + 1, words%first(pool(at + 1)%value + 1) - 2
        call put_byte_to(line_text, ichar(words%text%c(i)))
      end do
      call enter_name(words, line_text%c(1:line_text%length), name)
      call other_name(name, f)
    end if
    shift = number - pool(at)%line - 1
    do i = last + 1, end_of_file
      pool(i)%line = pool(i)%line + shift
      if (f > 0) pool(i)%file = f
    end do
  end subroutine change_line

  recursive subroutine open_condition(true)
    logical, intent(in) :: true
    if (conditions == condition_limit) call stop_with('conditions too deep')
    conditions = conditions + 1
    condition_state(conditions) = 1
    if (true) return
    condition_state(conditions) = 0
    call skip_group()
  end subroutine open_condition

  ! Goes to the next #elif, #else or #endif that belongs to this condition and decides there
  recursive subroutine skip_group()
    integer :: s, i, depth, last, name
    s = sources
    depth = 0
    i = source_at(s)
    do
      do while (i <= source_last(s))
        if (pool(i)%first .and. pool(i)%value == p_hash .and. pool(i)%kind == k_symbol) exit
        i = i + 1
      end do
      if (i >= source_last(s)) call stop_with('#if without #endif')
      i = i + 1
      if (pool(i)%first) cycle
      name = pool(i)%value
      if (name == w_if .or. name == w_ifdef .or. name == w_ifndef) depth = depth + 1
      if (name == w_endif) then
        if (depth == 0) then
          conditions = conditions - 1
          exit
        end if
        depth = depth - 1
      end if
      if (depth == 0 .and. condition_state(conditions) == 0) then
        if (name == w_else) exit
        if (name == w_elif) then
          last = i
          do while (last < source_last(s))
            if (pool(last + 1)%first) exit
            last = last + 1
          end do
          message_line = pool(i)%line
          if (condition_value(i + 1, last)) exit
        end if
      end if
    end do
    if (name /= w_endif) condition_state(conditions) = 1
    do while (i < source_last(s))                    ! the rest of the line
      if (pool(i + 1)%first) exit
      i = i + 1
    end do
    source_at(s) = i + 1
  end subroutine skip_group

  recursive subroutine include_file(at, last, next)
    integer, intent(in) :: at, last
    logical, intent(in) :: next
    integer :: i, base, f, first_folder, own
    logical :: quoted
    type(token) :: t
    if (at > last) call stop_with('#include without a file')
    base = token_count
    if (pool(at)%kind == k_name) then                ! a macro
      call open_source(at, last, s_part, 0)
      do
        call next_token(t)
        if (t%kind == k_end) exit
        call put_output(t)
      end do
      sources = sources - 1
    else
      do i = at, last
        call put_output(pool(i))
      end do
    end if
    line_text%length = 0
    quoted = tokens(base + 1)%kind == k_text
    if (quoted) then
      call put_name(line_text, words, tokens(base + 1)%value)
      line_text%length = line_text%length - 1
      do i = 1, line_text%length
        if (i > 1) line_text%c(i - 1) = line_text%c(i)
      end do
      line_text%length = line_text%length - 1
    else
      do i = base + 2, token_count
        if (tokens(i)%value == p_greater .and. tokens(i)%kind == k_symbol) exit
        call put_name(line_text, words, tokens(i)%value)
      end do
    end if
    token_count = base
    call enter_name(words, line_text%c(1:line_text%length), own)
    f = 0
    if (quoted .and. .not. next) call find_file(file_name(source_macro(sources)), own, .true., f)
    first_folder = 1
    if (next) first_folder = source_folder(sources) + 1
    if (f > 0) then
      call open_file(f, 0)
      return
    end if
    do i = first_folder, folders
      call find_file(folder(i), own, .false., f)
      if (f > 0) then
        call open_file(f, i)
        return
      end if
    end do
    call stop_with_name('file not found:', own)
  end subroutine include_file

  ! The file with the name own beside another file or in a folder. "a/b/../c" is "a/c"
  subroutine find_file(place, own, beside, f)
    integer, intent(in) :: place, own
    logical, intent(in) :: beside
    integer, intent(out) :: f
    integer :: length, i, k, n, from, to
    line_text%length = 0
    call put_name(line_text, words, place)
    length = line_text%length
    if (beside) then
      do while (length > 0)
        if (line_text%c(length) == '/') exit
        length = length - 1
      end do
    else if (length > 0) then
      if (length == 1 .and. line_text%c(1) == '.') then
        length = 0
      else
        length = length + 1
        call put_byte_to(line_text, 47)
      end if
    end if
    line_text%length = length
    from = words%first(own)
    to = words%first(own + 1) - 1
    i = from
    do while (i <= to)
      k = i                                          ! next part of the path, up to its /
      do while (k < to)
        if (words%text%c(k) == '/') exit
        k = k + 1
      end do
      if (part_is(i, k, '../') .and. line_text%length > 0) then
        line_text%length = line_text%length - 1
        do while (line_text%length > 0)
          if (line_text%c(line_text%length) == '/') exit
          line_text%length = line_text%length - 1
        end do
      else if (.not. part_is(i, k, './')) then
        do n = i, k
          call put_byte_to(line_text, ichar(words%text%c(n)))
        end do
      end if
      i = k + 1
    end do
    call enter_name(words, line_text%c(1:line_text%length), n)
    f = file_with_name(n)
  end subroutine find_file

  function part_is(from, to, part) result(r)
    integer, intent(in) :: from, to
    character(len=*), intent(in) :: part
    logical :: r
    integer :: i
    r = .false.
    if (to - from + 1 /= len(part)) return
    do i = 1, len(part)
      if (words%text%c(from + i - 1) /= part(i:i)) return
    end do
    r = .true.
  end function part_is

  ! ------ Expressions of #if (6.10.1), with 64 bits

  recursive function condition_value(at, last) result(r)
    integer, intent(in) :: at, last
    logical :: r
    integer(int64) :: value
    call evaluate(at, last, value)
    r = value /= 0
  end function condition_value

  recursive subroutine evaluate(at, last, value)
    integer, intent(in) :: at, last
    integer(int64), intent(out) :: value
    integer :: i, name, top, base, old_at, old_end
    logical :: parenthesis, unsigned
    type(token) :: t
    top = pool_top
    base = token_count
    old_at = value_at
    old_end = value_end
    i = at
    do while (i <= last)
      t = pool(i)
      if (t%kind == k_name .and. t%value == w_defined) then
        parenthesis = .false.
        if (i < last) parenthesis = pool(i + 1)%value == p_open
        if (parenthesis) i = i + 1
        if (i >= last) call stop_with('defined without a name')
        name = pool(i + 1)%value
        i = i + 1
        if (parenthesis) i = i + 1
        t%kind = k_number
        if (macro_with_name(name) > 0) call enter_text(words, '1', t%value)
        if (macro_with_name(name) == 0) call enter_text(words, '0', t%value)
      end if
      call put_token(t)
      i = i + 1
    end do
    call open_source(top + 1, pool_top, s_part, 0)
    do
      call next_token(t)
      if (t%kind == k_end) exit
      call put_output(t)
    end do
    sources = sources - 1
    pool_top = top
    value_at = base + 1
    value_end = token_count
    call choice_value(value, unsigned)
    if (value_at <= value_end) call stop_with('unexpected text in #if')
    token_count = base
    value_at = old_at
    value_end = old_end
  end subroutine evaluate

  function value_symbol() result(s)                  ! the next symbol, or 0
    integer :: s
    s = 0
    if (value_at > value_end) return
    if (tokens(value_at)%kind == k_symbol) s = tokens(value_at)%value
  end function value_symbol

  recursive subroutine choice_value(value, unsigned)
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    integer(int64) :: yes, no
    logical :: no_unsigned
    call binary_value(1, value, unsigned)
    if (value_symbol() /= p_question) return
    value_at = value_at + 1
    call choice_value(yes, unsigned)
    if (value_symbol() /= p_colon) call stop_with('? without : in #if')
    value_at = value_at + 1
    call choice_value(no, no_unsigned)
    unsigned = unsigned .or. no_unsigned
    if (value /= 0) then
      value = yes
    else
      value = no
    end if
  end subroutine choice_value

  recursive subroutine binary_value(lowest, value, unsigned)
    integer, intent(in) :: lowest
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    integer(int64) :: right
    logical :: right_unsigned
    integer :: symbol, level
    call single_value(value, unsigned)
    do
      symbol = value_symbol()
      level = order_of(symbol)
      if (level < lowest) return
      value_at = value_at + 1
      call binary_value(level + 1, right, right_unsigned)
      call calculate(symbol, value, right, unsigned, right_unsigned)
    end do
  end subroutine binary_value

  subroutine calculate(symbol, a, b, unsigned, right_unsigned)
    integer, intent(in) :: symbol
    integer(int64), intent(inout) :: a
    integer(int64), intent(in) :: b
    logical, intent(inout) :: unsigned             ! of a, then of the result
    logical, intent(in) :: right_unsigned
    logical :: truth
    truth = .false.
    if (symbol /= p_left .and. symbol /= p_right) unsigned = unsigned .or. right_unsigned
    select case (symbol)
    case (p_times)
      a = product_of(a, b)
    case (p_divide, p_modulo)
      if (b == 0) then
        a = 0                                        ! in a part that does not count, such as 0 && 1/0
      else if (symbol == p_divide) then
        a = quotient_of(a, b, unsigned)
      else
        a = difference_of(a, product_of(quotient_of(a, b, unsigned), b))
      end if
    case (p_plus)
      a = sum_of(a, b)
    case (p_minus)
      a = difference_of(a, b)
    case (p_left)
      a = ishft(a, int(b))
    case (p_right)
      a = shifted_right(a, int(b), unsigned)
    case (p_and)
      a = iand(a, b)
    case (p_or)
      a = ior(a, b)
    case (p_xor)
      a = ieor(a, b)
    case default
      select case (symbol)
      case (p_either)
        truth = a /= 0 .or. b /= 0
      case (p_both)
        truth = a /= 0 .and. b /= 0
      case (p_equal)
        truth = a == b
      case (p_not_equal)
        truth = a /= b
      case (p_less)
        truth = is_below(a, b, unsigned)
      case (p_greater)
        truth = is_below(b, a, unsigned)
      case (p_less_equal)
        truth = .not. is_below(b, a, unsigned)
      case (p_greater_equal)
        truth = .not. is_below(a, b, unsigned)
      end select
      a = 0
      if (truth) a = 1
      unsigned = .false.
    end select
  end subroutine calculate

  recursive subroutine single_value(value, unsigned)
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    integer :: kind, type
    logical :: correct
    value = 0
    unsigned = .false.
    if (value_at > value_end) call stop_with('#if without a value')
    kind = tokens(value_at)%kind
    value_at = value_at + 1
    select case (kind)
    case (k_name)                                    ! what is no macro counts as 0
    case (k_number)
      call read_integer(tokens(value_at - 1)%value, value, type, correct)
      if (.not. correct) call stop_with('no integer in #if')
      unsigned = type == t_u64                       ! 0xffffffff is no unsigned number with 64 bits, 1U is one
      if (type == t_u32) unsigned = words%text%c(words%first(tokens(value_at - 1)%value + 1) - 1) >= 'U'
    case (k_character)
      call read_character(tokens(value_at - 1)%value, value)
    case default
      select case (tokens(value_at - 1)%value)
      case (p_open)
        call choice_value(value, unsigned)
        if (value_symbol() /= p_close) call stop_with(') missing in #if')
        value_at = value_at + 1
      case (p_minus)
        call single_value(value, unsigned)
        value = difference_of(0_int64, value)
      case (p_plus)
        call single_value(value, unsigned)
      case (p_not)
        call single_value(value, unsigned)
        if (value == 0) then
          value = 1
        else
          value = 0
        end if
        unsigned = .false.
      case (p_complement)
        call single_value(value, unsigned)
        value = -1 - value
      case default
        call stop_with('unexpected symbol in #if')
      end select
    end select
  end subroutine single_value

  ! ------ A whole unit

  subroutine preprocess(f)                           ! define_text comes first, all macros are forgotten at the end
    integer, intent(in) :: f
    integer :: i
    type(token) :: t
    token_count = 0
    call open_file(f, 0)
    do
      call next_token(t)
      call put_output(t)
      if (t%kind == k_end) exit
    end do
    do i = 1, macros
      call set_macro(macro_name(i), 0)
    end do
    macros = 0
    parameters = 0
  end subroutine preprocess

end module c_preprocessor
