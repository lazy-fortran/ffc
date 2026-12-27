! F1: translates the part of Fortran in which the compiler ffc is written to A2, in one pass. Written in the Fortran of F0.
!
! It knows modules, integer, logical, character and derived types, arrays of constant size and allocatable ones, and the usual
! statements. What it does not know is rejected. That the types of numbers and arguments agree in detail is left to other compilers,
! which translate the same source as a test. Every index, every section and every division is checked while the program runs.
!
! The translated program: t6 = variables of modules and of the main program, t7 = frame of the present procedure.
!   Every integer and logical has 8 bytes, a character 1. A record or array fills up a multiple of 8.
!   Values are computed in t0, the right side of an operator in t1. Memory is never freed.
!   A pair is an address and a length or number of elements. An allocatable array is a pair in memory, and a value that is a
!   text or a part of an array is a pair in t0 and t1.
!   An argument has 8 bytes: the address of the variable or of a copy, or of a pair for a text or array.
!   Initial values are assigned when the program starts: these pieces of code are linked by the labels i0, i1, ...
program f1
  implicit none
  external :: get_byte, put_byte, put_error_byte

  ! The source: the words of the language, then the program, then a negative number
  integer, parameter :: line_end = 10, quote = 39, source_limit = 4000000
  integer :: source(source_limit), length, at, line        ! at = next character, line = its line

  ! The present token. Others are the character c + 256, two characters: c + 256 + 256*d
  integer, parameter :: k_end = 0, k_line = 1, k_number = 2, k_name = 3, k_text = 4, k_operator = 5
  integer :: kind, value                         ! value: number of the name or of the word between points, length of the text
  integer :: token_line, taken                   ! taken = result of take
  integer :: parts, part(3)                      ! of a number: 9 digits each, the first part may have less
  integer, parameter :: text_limit = 2000
  integer :: text(text_limit)

  ! Names. The first ones in the order in which they are entered below
  integer, parameter :: name_limit = 20000, hash_limit = 16384
  integer, parameter :: w_program = 1, w_module = 2, w_use = 3, w_only = 4, w_implicit = 5, w_private = 6, w_public = 7
  integer, parameter :: w_external = 8, w_contains = 9, w_end = 10, w_recursive = 11, w_subroutine = 12, w_function = 13
  integer, parameter :: w_result = 14, w_integer = 15, w_logical = 16, w_character = 17, w_type = 18, w_len = 19
  integer, parameter :: w_parameter = 20, w_allocatable = 21, w_intent = 22, w_if = 23, w_then = 24, w_else = 25, w_do = 26
  integer, parameter :: w_while = 27, w_exit = 28, w_cycle = 29, w_return = 30, w_stop = 31, w_call = 32, w_select = 33
  integer, parameter :: w_case = 34, w_default = 35, w_allocate = 36, w_deallocate = 37, w_move_alloc = 38
  integer, parameter :: w_true = 39, w_false = 40, w_and = 41, w_or = 42, w_not = 43, w_eqv = 44, w_neqv = 45
  integer, parameter :: w_size = 46, w_allocated = 47, w_ichar = 48, w_achar = 49, w_int = 50, w_abs = 51, w_len_trim = 52
  integer, parameter :: w_index = 53, w_iand = 54, w_ior = 55, w_ieor = 56, w_ishft = 57, w_mod = 58, w_min = 59, w_max = 60
  integer, parameter :: w_out = 61
  integer :: names, name_first(name_limit), name_length(name_limit), name_next(name_limit), hash_name(hash_limit)
  integer :: meaning(name_limit)                 ! the symbol that a name means at this place, or 0

  ! Symbols. The components of a type stand directly behind it
  integer, parameter :: symbol_limit = 40000
  integer, parameter :: c_constant = 1, c_static = 2, c_local = 3, c_argument = 4, c_component = 5, c_type = 6, c_procedure = 7
  integer, parameter :: t_integer = 1, t_int64 = 2, t_text = 3        ! or the symbol of a derived type. A logical is an integer
  integer :: symbols, class(symbol_limit), symbol_name(symbol_limit)
  integer :: before(symbol_limit)                ! what the name meant before
  integer :: unit_of(symbol_limit)               ! name of the module, 0 inside of procedures and types
  integer :: type_of(symbol_limit)
  integer :: size_of(symbol_limit)               ! number of elements, 0: no array, -1: a pair. Of a type: number of components
  integer :: length_of(symbol_limit)             ! characters of a text, -1: a pair. Bytes of a type. Arguments of a procedure
  integer :: owns(symbol_limit)                  ! 1 for a type with allocatable components
  integer :: place(symbol_limit)                 ! distance or value of a constant. 1: procedure with its body, 2: external

  integer :: unit, scope_first                   ! symbols behind scope_first belong to the present unit or procedure
  integer :: globals, frame, record_bytes, record_owns, labels
  integer :: starts                              ! number of the next piece of code for initial values
  integer :: result_symbol, exit_label, cycle_label

  ! The present expression
  integer, parameter :: x_constant = 1, x_value = 2, x_place = 3, x_pair = 4
  integer :: x                                   ! one of these: x_number, t0, in memory at base + distance, t0 and t1
  integer :: x_number, x_type, x_size, x_length  ! as in size_of and length_of
  integer :: base, distance                      ! base: 0, 6 or 7 for t0, t6 or t7
  integer :: allocating                          ! 1: an index at the end is the new size of an array

  integer, parameter :: line_limit = 100000
  integer :: line_checked(line_limit)            ! 1 if a check of this line can stop the program
  integer :: i

  names = 0
  length = 0
  symbols = t_text
  labels = 0
  starts = 0
  frame = 0
  allocating = 0
  record_bytes = 0
  record_owns = 0
  kind = k_end
  globals = 512                                  ! table of operations and memory of the runtime
  call enter('program module use only implicit private public external contains end recursive subroutine function ')
  call enter('result integer logical character type len parameter allocatable intent if then else do ')
  call enter('while exit cycle return stop call select case default allocate deallocate move_alloc ')
  call enter('true false and or not eqv neqv size allocated ichar achar int abs len_trim index iand ior ieor ishft mod min max ')
  call enter('out ')
  call read_source()
  at = 1
  line = 1
  do i = 1, w_out
    call next_token()
  end do
  call out_line('jump memory')
  call out_line(':start')
  call out_line('push t7')
  call out_line('stack_to t7')
  call out_line('reserve 1000')
  call out_line('jump i0')
  kind = k_line
  call next_token()
  do while (kind /= k_end)
    call program_unit()
  end do
  call out_number(':i', starts)
  call out_line('call main')
  call out_line('set t0 0')
  call out_line('jump x_stop')
  call out_line(':memory')
  call out_line('copy t5 t0')
  call out_number('set t0 ', globals)
  call out_line('load64 t1 t5 18')
  call out_line('call_address t1')
  call out_line('copy t6 t0')
  call out_line('store64 t5 t6 0')
  call out_line('jump start')
  call write_checks()

contains

  ! ====== Output ======

  subroutine out(s)
    character(len=*), intent(in) :: s
    integer :: i
    do i = 1, len(s)
      call put_byte(ichar(s(i:i)))
    end do
  end subroutine out

  subroutine out_line(s)
    character(len=*), intent(in) :: s
    call out(s)
    call put_byte(line_end)
  end subroutine out_line

  recursive subroutine out_hex(n)                ! 0 or more
    integer, intent(in) :: n
    integer :: digit
    if (n > 15) call out_hex(n/16)
    digit = mod(n, 16)
    if (digit < 10) then
      call put_byte(ichar('0') + digit)
    else
      call put_byte(ichar('a') + digit - 10)
    end if
  end subroutine out_hex

  subroutine out_number(s, n)                    ! an instruction with a number at its end
    character(len=*), intent(in) :: s
    integer, intent(in) :: n
    call out(s)
    call out_hex(n)
    call put_byte(line_end)
  end subroutine out_number

  subroutine out_signed(s, n)                    ! the same with 32 bits
    character(len=*), intent(in) :: s
    integer, intent(in) :: n
    integer :: shift
    call out(s)
    do shift = 28, 0, -4
      call out_hex(iand(ishft(n, -shift), 15))
    end do
    call put_byte(line_end)
  end subroutine out_signed

  subroutine out_set(s, n)                       ! the same with 64 bits
    character(len=*), intent(in) :: s
    integer, intent(in) :: n
    call out(s)
    if (n < 0) call out('ffffffff')
    call out_signed('', n)
  end subroutine out_set

  subroutine memory(s, its_base, its_distance)   ! an instruction with an address
    character(len=*), intent(in) :: s
    integer, intent(in) :: its_base, its_distance
    call out(s)
    call out_hex(its_base)
    call out_signed(' ', its_distance)
  end subroutine memory

  subroutine out_check(s)                        ! a jump out of the program, which then shows the line
    character(len=*), intent(in) :: s
    call out_number(s, token_line)
    line_checked(token_line) = 1
  end subroutine out_check

  subroutine write_checks()
    integer :: i
    do i = 1, line
      if (line_checked(i) == 1) then
        call out_number(':c', i)
        call out_number('set t3 ', i)
        call out_line('jump x_outside')
      end if
    end do
  end subroutine write_checks

  ! ====== Errors ======

  subroutine error(reason)
    character(len=*), intent(in) :: reason
    integer :: i
    call error_text('line ')
    call error_number(token_line)
    call error_text(': ')
    call error_text(reason)
    if (kind == k_name) then
      call error_text(', near: ')
      do i = 1, name_length(value)
        call put_error_byte(source(name_first(value) + i - 1))
      end do
    end if
    call put_error_byte(line_end)
    stop 1
  end subroutine error

  subroutine error_text(s)
    character(len=*), intent(in) :: s
    integer :: i
    do i = 1, len(s)
      call put_error_byte(ichar(s(i:i)))
    end do
  end subroutine error_text

  recursive subroutine error_number(n)
    integer, intent(in) :: n
    if (n > 9) call error_number(n/10)
    call put_error_byte(ichar('0') + mod(n, 10))
  end subroutine error_number

  subroutine limit(n, most)
    integer, intent(in) :: n, most
    if (n > most) call error('program too large')
  end subroutine limit

  ! ====== Tokens ======

  subroutine add_source(c)
    integer, intent(in) :: c
    length = length + 1
    call limit(length, source_limit - 1)
    source(length) = c
  end subroutine add_source

  subroutine enter(s)
    character(len=*), intent(in) :: s
    integer :: i
    do i = 1, len(s)
      call add_source(ichar(s(i:i)))
    end do
  end subroutine enter

  subroutine read_source()
    integer :: c
    call get_byte(c)
    do while (c >= 0)
      call add_source(c)
      call get_byte(c)
    end do
    source(length + 1) = -1
  end subroutine read_source

  function is_digit(c) result(r)
    integer, intent(in) :: c
    integer :: r
    r = 0
    if (c >= ichar('0') .and. c <= ichar('9')) r = 1
  end function is_digit

  function is_letter(c) result(r)                ! also a digit or underscore behind one
    integer, intent(in) :: c
    integer :: r
    r = is_digit(c)
    if (c >= ichar('a') .and. c <= ichar('z') .or. c == ichar('_')) r = 1
  end function is_letter

  subroutine read_name()                         ! value = its number, a new one if it is unknown
    integer :: first, hash, i
    first = at
    hash = 0
    do while (is_letter(source(at)) == 1)
      hash = iand(31*hash + source(at), hash_limit - 1)
      at = at + 1
    end do
    value = hash_name(hash + 1)
    do while (value /= 0)
      if (name_length(value) == at - first) then
        do i = 1, at - first
          if (source(name_first(value) + i - 1) /= source(first + i - 1)) exit
        end do
        if (i > at - first) return
      end if
      value = name_next(value)
    end do
    names = names + 1
    call limit(names, name_limit)
    name_first(names) = first
    name_length(names) = at - first
    name_next(names) = hash_name(hash + 1)
    hash_name(hash + 1) = names
    meaning(names) = 0
    value = names
  end subroutine read_name

  subroutine read_number()                       ! digits, perhaps _int64
    integer :: first, i
    first = at
    do while (is_digit(source(at)) == 1)
      at = at + 1
    end do
    parts = 1
    part(1) = 0
    do i = first, at - 1
      if (i > first .and. mod(at - i, 9) == 0) then
        parts = parts + 1
        if (parts > 3) call error('number too large')
        part(parts) = 0
      end if
      part(parts) = 10*part(parts) + (source(i) - ichar('0'))
    end do
    value = 0
    if (is_letter(source(at)) == 1) call read_name()       ! value /= 0: _int64
  end subroutine read_number

  subroutine read_text(mark)
    integer, intent(in) :: mark
    value = 0
    do while (source(at) /= mark .or. source(at + 1) == mark)
      if (source(at) < 32) call error('quote missing')
      if (source(at) == mark) at = at + 1
      value = value + 1
      call limit(value, text_limit)
      text(value) = source(at)
      at = at + 1
    end do
    at = at + 1
  end subroutine read_text

  subroutine next_token()
    integer :: c, d, continued
    continued = 0
    if (kind == k_line) continued = 1            ! empty lines are no tokens
    c = source(at)
    do while (c == ichar(' ') .or. c == ichar('&') .or. c == ichar('!') .or. c == line_end .and. continued == 1)
      at = at + 1
      if (c == line_end) line = line + 1
      if (c == ichar('&')) continued = 1
      if (c == ichar('!')) then
        do while (source(at) /= line_end .and. source(at) >= 0)
          at = at + 1
        end do
      end if
      c = source(at)
    end do
    token_line = line
    call limit(line, line_limit)
    kind = k_end
    if (c < 0) return
    if (is_digit(c) == 1) then
      kind = k_number
      call read_number()
      return
    end if
    if (is_letter(c) == 1) then
      kind = k_name
      call read_name()
      return
    end if
    at = at + 1
    d = source(at)
    if (c == line_end) then
      kind = k_line
      line = line + 1
    else if (c == quote .or. c == ichar('"')) then
      kind = k_text
      call read_text(c)
    else if (c == ichar('.')) then
      kind = k_operator
      call read_name()
      if (source(at) /= c .or. value < w_true .or. value > w_neqv) call error('unknown operator')
      at = at + 1
    else
      kind = c + 256
      if (d == ichar('=') .and. (c == d .or. c == ichar('/') .or. c == ichar('<') .or. c == ichar('>')) &
        .or. d == ichar(':') .and. c == d) then
        kind = kind + 256*d
        at = at + 1
      end if
    end if
  end subroutine next_token

  function is(s) result(r)                       ! 1 if this symbol of one or two characters stands here
    character(len=*), intent(in) :: s
    integer :: r, wanted
    wanted = ichar(s(1:1)) + 256
    if (len(s) == 2) wanted = wanted + 256*ichar(s(len(s):len(s)))
    r = 0
    if (kind == wanted) r = 1
  end function is

  function is_word(word) result(r)
    integer, intent(in) :: word
    integer :: r
    r = 0
    if (kind == k_name .and. value == word) r = 1
  end function is_word

  subroutine take(s)                             ! taken = 1 if this symbol stood here
    character(len=*), intent(in) :: s
    taken = is(s)
    if (taken == 1) call next_token()
  end subroutine take

  subroutine expect(s)
    character(len=*), intent(in) :: s
    call take(s)
    if (taken == 1) return
    call error_text('missing: ')
    call error_text(s)
    call error_text('  ')
    call error('syntax')
  end subroutine expect

  subroutine take_word(word)                     ! taken = 1 if this word stood here
    integer, intent(in) :: word
    taken = is_word(word)
    if (taken == 1) call next_token()
  end subroutine take_word

  subroutine take_name(name)
    integer, intent(out) :: name
    if (kind /= k_name) call error('name expected')
    name = value
    call next_token()
  end subroutine take_name

  subroutine expect_word(word)
    integer, intent(in) :: word
    call take_word(word)
    if (taken == 0) call error('another word expected')
  end subroutine expect_word

  subroutine end_of_line()
    if (kind /= k_line .and. kind /= k_end) call error('end of the line expected')
    call next_token()
  end subroutine end_of_line

  subroutine skip_line()
    do while (kind /= k_line .and. kind /= k_end)
      call next_token()
    end do
    call next_token()
  end subroutine skip_line

  ! ====== Symbols ======

  subroutine new_symbol(name, its_class, s)
    integer, intent(in) :: name, its_class
    integer, intent(out) :: s
    symbols = symbols + 1
    call limit(symbols, symbol_limit)
    s = symbols
    symbol_name(s) = name
    class(s) = its_class
    type_of(s) = 0
    size_of(s) = 0
    length_of(s) = 0
    place(s) = 0
    owns(s) = 0
    unit_of(s) = 0
    if (its_class == c_component) return
    if (its_class /= c_local .and. its_class /= c_argument) unit_of(s) = unit
    if (meaning(name) > scope_first) call error('name used twice')
    before(s) = meaning(name)
    meaning(name) = s
  end subroutine new_symbol

  subroutine leave_scope(first)                  ! of a procedure
    integer, intent(in) :: first
    integer :: s
    do s = symbols, first + 1, -1
      if (class(s) /= c_component .and. class(s) /= c_procedure) meaning(symbol_name(s)) = before(s)
    end do
  end subroutine leave_scope

  function bytes(its_type, its_length) result(r) ! of one element
    integer, intent(in) :: its_type, its_length
    integer :: r
    r = 8
    if (its_type == t_text) r = its_length
    if (its_type > t_text) r = length_of(its_type)
  end function bytes

  subroutine new_label(label)
    integer, intent(out) :: label
    labels = labels + 1
    label = labels
  end subroutine new_label

  subroutine new_copy(its_bytes, its_distance)   ! space in the frame
    integer, intent(in) :: its_bytes
    integer, intent(out) :: its_distance
    frame = frame + (its_bytes + 7)/8*8
    if (frame > 1000000) call error('too many bytes of local variables')
    its_distance = -frame
  end subroutine new_copy

  subroutine frame_address(its_distance)
    integer, intent(in) :: its_distance
    call out_line('copy t0 t7')
    call out_signed('add_number t0 ', its_distance)
  end subroutine frame_address

  ! ====== Places, values and pairs ======

  subroutine set_value(its_kind, its_type)       ! the expression is a single number
    integer, intent(in) :: its_kind, its_type
    x = its_kind
    x_type = its_type
    x_size = 0
    x_length = 0
  end subroutine set_value

  subroutine to_value()                          ! the number to t0
    if (x_type > t_int64 .or. x_size /= 0) call error('number expected')
    if (x == x_constant) call out_set('set t0 ', x_number)
    if (x == x_place) call memory('load64 t0 t', base, distance)
    x = x_value
  end subroutine to_value

  subroutine to_address()                        ! of the place to t0
    if (x /= x_place) call error('variable expected')
    if (base /= 0) call out_number('copy t0 t', base)
    if (distance /= 0) call out_signed('add_number t0 ', distance)
    base = 0
    distance = 0
  end subroutine to_address

  function is_pair() result(r)                   ! 1 if the place holds a pair
    integer :: r
    r = 0
    if (x_size < 0 .or. x_size == 0 .and. x_length < 0) r = 1
  end function is_pair

  subroutine to_pair()                           ! a text or array to t0 and t1
    if (x_size == 0 .and. x_type /= t_text) call error('text or array expected')
    if (x == x_pair) return
    if (is_pair() == 1) then
      call memory('load64 t1 t', base, distance + 8)
      call memory('load64 t0 t', base, distance)
    else
      call to_address()
      if (x_size == 0) call out_number('set t1 ', x_length)
      if (x_size /= 0) call out_number('set t1 ', x_size)
    end if
    x = x_pair
  end subroutine to_pair

  subroutine text_constant()                     ! its bytes stand between the instructions
    integer :: label, i
    call new_label(label)
    call out_number('jump l', label)
    call out_number(':d', label)
    do i = 1, value
      call out_hex(text(i)/16)
      call out_hex(mod(text(i), 16))
      call out_line('')
    end do
    call out_number(':l', label)
    call out_number('address t0 d', label)
    call out_number('set t1 ', value)
    x = x_pair
    x_type = t_text
    x_size = 0
    x_length = value
    call next_token()
  end subroutine text_constant

  subroutine number_constant()
    integer :: i
    x_number = part(1)
    call set_value(x_constant, t_integer)
    if (value /= 0) x_type = t_int64
    if (parts > 1) then
      call to_value()
      do i = 2, parts
        call out_line('set t1 3b9aca00')         ! 10**9
        call out_line('multiply t0 t1')
        call out_signed('add_number t0 ', part(i))
      end do
    end if
    call next_token()
  end subroutine number_constant

  recursive subroutine variable(s)               ! with everything behind its name
    integer, intent(in) :: s
    integer :: i
    if (class(s) == c_constant) then
      call set_value(x_constant, type_of(s))
      x_number = place(s)
      return
    end if
    if (class(s) > c_argument) call error('no variable')
    x = x_place
    x_type = type_of(s)
    x_size = size_of(s)
    x_length = length_of(s)
    distance = place(s)
    base = 7
    if (class(s) == c_static) base = 6
    if (class(s) == c_argument) then
      call memory('load64 t0 t', base, distance)
      base = 0
      distance = 0
      if (x_type == t_text .and. x_size == 0 .and. x_length >= 0) call out_line('load64 t0 t0 0')   ! only the first characters
    end if
    do while (is('(') == 1 .or. is('%') == 1)
      if (is('(') == 1) then
        call next_token()
        call element()
      else
        call next_token()
        if (x_type <= t_text .or. x_size /= 0 .or. x /= x_place) call error('no component')
        do i = x_type + 1, x_type + size_of(x_type)
          if (kind == k_name .and. symbol_name(i) == value) exit
        end do
        if (i > x_type + size_of(x_type)) call error('unknown component')
        call next_token()
        distance = distance + place(i)
        x_type = type_of(i)
        x_size = size_of(i)
        x_length = length_of(i)
      end if
    end do
  end subroutine variable

  recursive subroutine element()                 ! or a section (i:j), or the new size of an array. Behind the parenthesis
    integer :: its_type, its_size, its_length, its_base, its_distance, pair, count, its_bytes, is_section, is_new
    its_type = x_type
    its_size = x_size
    its_length = x_length
    its_base = base
    its_distance = distance
    pair = is_pair()
    is_new = allocating
    allocating = 0
    if (x_size == 0 .and. x_type /= t_text) call error('no array')
    if (x /= x_place) call error('a section has no elements here')
    count = its_size
    if (its_size == 0) count = its_length
    its_bytes = 1
    if (its_size /= 0) its_bytes = bytes(its_type, its_length)
    if (its_base == 0) call out_line('push t0')
    call expression()
    call to_value()
    is_section = is(':')
    if (is_section == 1) then
      call out_line('push t0')
      call next_token()
      call expression()
      call to_value()
      call out_line('pop t3')
    end if
    if (its_size == 0 .and. is_section == 0) call error('a text has only sections')
    if (its_base == 0) call out_line('pop t2')
    if (its_base /= 0) call out_number('copy t2 t', its_base)
    call expect(')')
    allocating = is_new
    if (is_new == 1 .and. (is(',') == 1 .or. is(')') == 1)) then
      if (its_size >= 0 .or. is_section == 1) call error('not allocatable')
      call out_signed('add_number t2 ', its_distance)
      call out_number('set t1 ', its_bytes)
      call out_line('call x_allocate')
      call out_check('jump_is t0 0 c')
      allocating = 0
      return
    end if
    if (pair == 1) then
      call memory('load64 t1 t', 2, its_distance + 8)
      call memory('load64 t2 t', 2, its_distance)
      its_distance = 0
    else
      call out_number('set t1 ', count)
    end if
    if (is_section == 1) then
      call out_line('call x_section')
      call out_check('jump_is t3 0 c')
    else
      call out_line('add_number t0 ffffffff')
      call out_check('jump_outside t0 t1 c')
    end if
    if (its_bytes > 1) then
      call out_number('set t3 ', its_bytes)
      call out_line('multiply t0 t3')
    end if
    call out_line('add t0 t2')
    x = x_place
    base = 0
    distance = its_distance
    x_type = its_type
    x_size = 0
    x_length = its_length
    if (is_section == 1) then
      call to_address()
      x = x_pair
      x_size = its_size
    end if
  end subroutine element

  ! ====== Expressions ======

  recursive subroutine expression()
    call binary(1)
  end subroutine expression

  recursive subroutine arguments(s)              ! of a call. The procedure may follow later
    integer, intent(in) :: s
    integer :: signature, count, copy
    signature = 1                                ! one number for the kinds of all arguments
    count = 0
    call take('(')
    if (taken == 1) then
      call take(')')
      do while (taken == 0)
        call expression()
        signature = mod(31*signature + argument_kind(x_type, x_size, x_length), 60000011)
        if (x == x_place .and. is_pair() == 1) then
          call to_address()
        else if (x_type == t_text .or. x_size /= 0) then
          call to_pair()
          call new_copy(16, copy)
          call memory('store64 t0 t', 7, copy)
          call memory('store64 t1 t', 7, copy + 8)
          call frame_address(copy)
        else if (x == x_place) then
          call to_address()
        else
          call to_value()
          call new_copy(8, copy)
          call memory('store64 t0 t', 7, copy)
          call frame_address(copy)
        end if
        call out_line('push t0')
        count = count + 1
        if (is(')') == 0) call expect(',')
        call take(')')
      end do
    end if
    if (class(s) /= c_procedure) call error('no procedure')
    if (length_of(s) == 0) length_of(s) = signature
    if (length_of(s) /= signature) call error('other arguments than before')
    call out_procedure('call ', s)
    if (count > 0) call out_number('drop ', 8*count)
    if (type_of(s) == 0) type_of(s) = t_integer  ! compared with the function when that follows
    call set_value(x_value, type_of(s))
  end subroutine arguments

  function argument_kind(its_type, its_size, its_length) result(r)
    integer, intent(in) :: its_type, its_size, its_length
    integer :: r
    r = 2*its_type
    if (its_size /= 0) r = r + 1
    if (its_size /= 0 .and. its_type == t_text) r = r + 100000*its_length
  end function argument_kind

  subroutine out_procedure(s, its_symbol)
    character(len=*), intent(in) :: s
    integer, intent(in) :: its_symbol
    integer :: name, i
    call out(s)
    if (place(its_symbol) == 2) then
      call out('x_')
      name = symbol_name(its_symbol)
      do i = 1, name_length(name)
        call put_byte(source(name_first(name) + i - 1))
      end do
      call out_line('')
    else
      call out_number('f', its_symbol)
    end if
  end subroutine out_procedure

  subroutine procedure_symbol(name, s)           ! a new one if the name means nothing yet
    integer, intent(in) :: name
    integer, intent(out) :: s
    s = meaning(name)
    if (s == 0) call new_symbol(name, c_procedure, s)
  end subroutine procedure_symbol

  recursive subroutine primary()
    integer :: name, s
    if (kind == k_number) then
      call number_constant()
    else if (kind == k_text) then
      call text_constant()
    else if (kind == k_operator) then
      if (value > w_false) call error('unexpected operator')
      x_number = w_false - value
      call set_value(x_constant, t_integer)
      call next_token()
    else if (is('(') == 1) then
      call next_token()
      call expression()
      call expect(')')
      if (x_type <= t_int64 .and. x == x_place) call to_value()     ! as an argument this is no variable
    else
      call take_name(name)
      if (meaning(name) == 0 .and. (name == w_len .or. name >= w_size .and. name <= w_max)) then
        call expect('(')
        call intrinsic_function(name)
        call expect(')')
      else
        call procedure_symbol(name, s)
        if (class(s) == c_procedure) then
          if (is('(') == 0) call error('unknown name')
          call arguments(s)
        else
          call variable(s)
        end if
      end if
    end if
  end subroutine primary

  recursive subroutine intrinsic_function(name)  ! its arguments
    integer, intent(in) :: name
    integer :: label, copy, its_type
    call expression()
    its_type = t_integer
    if (name == w_len .or. name == w_size) then
      if (name == w_len .and. x_size /= 0 .or. name == w_size .and. x_size == 0) call error('wrong argument')
      call to_pair()
      call out_line('copy t0 t1')
    else if (name == w_len_trim) then
      call to_pair()
      call out_line('call x_len_trim')
    else if (name == w_allocated) then
      if (x_size >= 0 .or. x /= x_place) call error('allocatable array expected')
      call memory('load64 t0 t', base, distance)
      call equals_zero()
      call equals_zero()
    else if (name == w_ichar) then
      if (x_size /= 0) call error('one character expected')
      call to_pair()
      call out_line('load8 t0 t0 0')
    else if (name == w_achar) then
      call to_value()
      call new_copy(8, copy)
      call memory('store64 t0 t', 7, copy)
      x = x_place
      x_type = t_text
      x_length = 1
      base = 7
      distance = copy
      return
    else if (name == w_int) then
      call to_value()
      call take(',')
      if (taken == 1) then
        call next_token()                        ! int64
        its_type = t_int64
      else
        call out_line('extend32 t0')
      end if
    else if (name == w_abs) then
      its_type = x_type
      call to_value()
      call new_label(label)
      call out_line('set t1 0')
      call out_number('jump_less_equal t1 t0 l', label)
      call out_line('subtract t1 t0')
      call out_line('copy t0 t1')
      call out_number(':l', label)
    else if (name == w_index) then
      call to_pair()
      call out_line('push t0')
      call out_line('push t1')
      call expect(',')
      call expression()
      call to_pair()
      call out_line('copy t2 t0')
      call out_line('copy t3 t1')
      call out_line('pop t1')
      call out_line('pop t0')
      call out_line('call x_index')
    else
      call to_value()
      do while (is(',') == 1)                    ! min and max may have more than two
        call next_token()
        call out_line('push t0')
        its_type = x_type
        call expression()
        if (name == w_ishft .and. x_type <= t_int64) x_type = its_type
        call operate(name, its_type, x_value, 0)
      end do
      its_type = x_type
    end if
    call set_value(x_value, its_type)
  end subroutine intrinsic_function

  subroutine equals_zero()                       ! 1 for 0, 0 for everything else
    call out_line('set t1 0')
    call out_line('equal t0 t1')
  end subroutine equals_zero

  function level() result(r)                     ! of the operator that stands here, 0 if there is none
    integer :: r
    r = 0
    if (kind == k_operator .and. value >= w_eqv) r = 1
    if (kind == k_operator .and. value == w_or) r = 2
    if (kind == k_operator .and. value == w_and) r = 3
    if (is('==') == 1 .or. is('/=') == 1) r = 5
    if (is('<') == 1 .or. is('>') == 1 .or. is('<=') == 1 .or. is('>=') == 1) r = 5
    if (is('+') == 1 .or. is('-') == 1) r = 6
    if (is('*') == 1 .or. is('/') == 1) r = 7
  end function level

  subroutine operate(operator, its_type, left, left_number)          ! left side: a constant, or pushed. Right side: x
    integer, intent(in) :: operator, its_type, left, left_number
    integer :: c, d, label, right, result_type
    if (its_type /= x_type .and. (its_type > t_int64 .or. x_type > t_int64) .or. x_type > t_text) call error('different types')
    right = x
    c = operator
    d = 0
    if (operator >= 256) then
      c = mod(operator, 256)
      d = operator/256 - 1                       ! the second character, 0 if there is none
    end if
    result_type = t_integer
    if (operator < 256 .or. d == 0 .and. c /= ichar('<') .and. c /= ichar('>')) then           ! no comparison
      if (its_type == t_int64 .or. x_type == t_int64) result_type = t_int64
    end if
    if (x_type == t_text) then
      call to_pair()
      call out_line('copy t2 t0')
      call out_line('copy t3 t1')
      call out_line('pop t1')
      call out_line('pop t0')
      call out_line('call x_compare_text')
      call out_line('set t1 0')
    else
      if (x == x_constant) call out_set('set t1 ', x_number)
      if (x /= x_constant) then
        call to_value()
        call out_line('copy t1 t0')
      end if
      if (left == x_constant) call out_set('set t0 ', left_number)
      if (left /= x_constant) call out_line('pop t0')
    end if
    call set_value(x_value, result_type)
    if ((c == ichar('/') .and. d == 0 .or. operator == w_mod) .and. right /= x_constant) call out_check('jump_is t1 0 c')
    if (operator == w_mod) call out_line('remainder t0 t1')
    if (operator == w_and .or. operator == w_iand) call out_line('and t0 t1')
    if (operator == w_or .or. operator == w_ior) call out_line('or t0 t1')
    if (operator == w_neqv .or. operator == w_ieor) call out_line('xor t0 t1')
    if (operator == w_eqv) call out_line('equal t0 t1')
    if (operator == w_ishft .and. result_type == t_int64) call out_line('call x_ishft')
    if (operator == w_ishft .and. result_type == t_integer) call out_line('call x_ishft32')
    if (operator == w_min .or. operator == w_max) then
      call new_label(label)
      if (operator == w_min) call out_number('jump_less t0 t1 l', label)
      if (operator == w_max) call out_number('jump_less t1 t0 l', label)
      call out_line('copy t0 t1')
      call out_number(':l', label)
    end if
    if (operator < 256) return
    if (c == ichar('*')) call out_line('multiply t0 t1')
    if (c == ichar('+')) call out_line('add t0 t1')
    if (c == ichar('-')) call out_line('subtract t0 t1')
    if (c == ichar('/') .and. d == 0) call out_line('divide t0 t1')
    if (c == ichar('=') .or. c == ichar('/') .and. d /= 0) call out_line('equal t0 t1')
    if (c == ichar('<') .and. d == 0 .or. c == ichar('>') .and. d /= 0) call out_line('less t0 t1')
    if (c == ichar('<') .and. d /= 0 .or. c == ichar('>') .and. d == 0) call out_line('less_equal t0 t1')
    if (c == ichar('>') .or. c == ichar('/') .and. d /= 0) call equals_zero()
  end subroutine operate

  function is_small(n) result(r)                 ! 1 if a product with another such number has at most 32 bits
    integer, intent(in) :: n
    integer :: r
    r = 0
    if (n > -30000 .and. n < 30000) r = 1
  end function is_small

  recursive subroutine binary(least)             ! operators of this level and higher ones
    integer, intent(in) :: least
    integer :: operator, present, left, left_number, its_type
    if (kind == k_operator .and. value == w_not) then
      call next_token()
      call binary(5)
      call to_value()
      call equals_zero()
    else if (is('-') == 1) then
      call next_token()
      call binary(7)
      if (x == x_constant) then
        x_number = -x_number
      else
        call to_value()
        call out_line('copy t1 t0')
        call out_line('set t0 0')
        call out_line('subtract t0 t1')
      end if
    else
      call primary()
    end if
    present = level()
    do while (present >= least)
      operator = kind
      if (kind == k_operator) operator = value
      left = x
      left_number = x_number
      its_type = x_type
      if (x_type == t_text) then
        call to_pair()
        call out_line('push t0')
        call out_line('push t1')
      else if (x /= x_constant) then
        call to_value()
        call out_line('push t0')
      end if
      if (x_size /= 0) call error('no operator for arrays')
      if (its_type == t_text .and. present /= 5) call error('no operator for texts')
      call next_token()
      call binary(present + 1)
      if (left == x_constant .and. x == x_constant .and. present >= 6 .and. operator /= ichar('/') + 256 &
        .and. is_small(left_number) == 1 .and. is_small(x_number) == 1) then
        if (operator == ichar('+') + 256) x_number = left_number + x_number
        if (operator == ichar('-') + 256) x_number = left_number - x_number
        if (operator == ichar('*') + 256) x_number = left_number*x_number
        if (its_type == t_int64) x_type = t_int64
      else
        call operate(operator, its_type, left, left_number)
      end if
      present = level()
      if (present == 0) return
    end do
  end subroutine binary

  ! ====== Statements ======

  recursive subroutine assign()                  ! what follows to the place in x
    integer :: its_type, its_base, its_distance
    if (x_size /= 0 .or. x /= x_place .and. x_type /= t_text) call error('no variable with a single value')
    its_type = x_type
    if (x_type > t_int64) then
      if (x_type == t_text) call to_pair()
      if (x_type /= t_text) call to_address()
      call out_line('push t0')
      if (x_type == t_text) call out_line('push t1')
    else if (base == 0) then
      call out_line('push t0')
    end if
    its_base = base
    its_distance = distance
    call expression()
    if (x_type /= its_type .and. (x_type /= t_integer .or. its_type /= t_int64) .or. x_size /= 0) call error('wrong type')
    if (its_type == t_text) then
      call to_pair()
      call out_line('pop t3')
      call out_line('pop t2')
      call out_line('call x_assign_text')
    else if (its_type > t_text) then
      if (owns(its_type) == 1) call error('allocatable components are not copied')
      call to_address()
      call out_line('pop t2')
      call out_number('set t1 ', bytes(its_type, 0))
      call out_line('call x_copy')
    else
      call to_value()
      if (its_base == 0) call out_line('pop t1')
      if (its_base == 0) its_base = 1
      call memory('store64 t0 t', its_base, its_distance)
    end if
  end subroutine assign

  recursive subroutine condition(label)          ! in parentheses, jumps if it is false
    integer, intent(in) :: label
    call expect('(')
    call expression()
    call to_value()
    call expect(')')
    call out_number('jump_is t0 0 l', label)
  end subroutine condition

  subroutine end_of(word)
    integer, intent(in) :: word
    call expect_word(w_end)
    call expect_word(word)
  end subroutine end_of

  recursive subroutine if_statement()
    integer :: other, behind
    call new_label(other)
    call condition(other)
    call take_word(w_then)
    if (taken == 0) then
      call simple_statement()
      call out_number(':l', other)
      return
    end if
    call new_label(behind)
    call block()
    call out_number('jump l', behind)
    call out_number(':l', other)
    call take_word(w_else)
    if (taken == 1 .and. is_word(w_if) == 1) then
      call next_token()
      call if_statement()
    else
      if (taken == 1) call block()
      call end_of(w_if)
    end if
    call out_number(':l', behind)
  end subroutine if_statement

  recursive subroutine do_statement()
    integer :: old_exit, old_cycle, top, name, its_base, its_distance, last, step
    old_exit = exit_label
    old_cycle = cycle_label
    call new_label(exit_label)
    call new_label(cycle_label)
    if (kind == k_line .or. is_word(w_while) == 1) then
      call out_number(':l', cycle_label)
      call take_word(w_while)
      if (taken == 1) call condition(exit_label)
    else
      call take_name(name)
      if (meaning(name) == 0) call error('unknown name')
      call variable(meaning(name))
      if (x /= x_place .or. x_type > t_int64 .or. x_size /= 0 .or. base == 0) call error('no variable for a loop')
      its_base = base
      its_distance = distance
      call expect('=')
      call expression()
      call to_value()
      call out_line('push t0')
      call expect(',')
      call expression()
      call to_value()
      call new_copy(8, last)
      call memory('store64 t0 t', 7, last)
      call take(',')
      step = 1
      if (taken == 1) then
        call expression()
        if (x /= x_constant .or. x_number == 0) call error('constant expected')
        step = x_number
      end if
      call new_label(top)
      call out_line('pop t0')
      call out_number('jump l', top)
      call out_number(':l', cycle_label)
      call memory('load64 t0 t', its_base, its_distance)
      call out_signed('add_number t0 ', step)
      call out_number(':l', top)
      call memory('store64 t0 t', its_base, its_distance)
      call memory('load64 t1 t', 7, last)
      if (step > 0) call out_number('jump_less t1 t0 l', exit_label)
      if (step < 0) call out_number('jump_less t0 t1 l', exit_label)
    end if
    call block()
    call end_of(w_do)
    call out_number('jump l', cycle_label)
    call out_number(':l', exit_label)
    exit_label = old_exit
    cycle_label = old_cycle
  end subroutine do_statement

  recursive subroutine select_statement()        ! the value stands in the frame
    integer :: its_type, copy, behind, next, body
    call expect_word(w_case)
    call expect('(')
    call expression()
    call expect(')')
    call end_of_line()
    its_type = x_type
    call new_copy(16, copy)
    if (its_type == t_text) call to_pair()
    if (its_type /= t_text) call to_value()
    call memory('store64 t0 t', 7, copy)
    call memory('store64 t1 t', 7, copy + 8)
    call new_label(behind)
    call take_word(w_case)
    do while (taken == 1)
      call new_label(next)
      call take_word(w_default)
      if (taken == 1) then
        next = 0
      else
        call new_label(body)
        call expect('(')
        taken = 0
        do while (taken == 0)
          call memory('load64 t0 t', 7, copy)
          call out_line('push t0')
          if (its_type == t_text) then
            call memory('load64 t1 t', 7, copy + 8)
            call out_line('push t1')
          end if
          call expression()
          call operate(256 + ichar('=') + 256*ichar('='), its_type, x_value, 0)
          call out_number('jump_is t0 1 l', body)
          if (is(')') == 0) call expect(',')
          call take(')')
        end do
        call out_number('jump l', next)
        call out_number(':l', body)
      end if
      call block()
      call out_number('jump l', behind)
      if (next /= 0) call out_number(':l', next)
      call take_word(w_case)
      if (taken == 1 .and. next == 0) call error('case default has to be the last one')
    end do
    call end_of(w_select)
    call out_number(':l', behind)
  end subroutine select_statement

  recursive subroutine memory_statement(word)    ! allocate, deallocate or move_alloc
    integer, intent(in) :: word
    integer :: name, count
    count = 0
    call expect('(')
    taken = 0
    do while (taken == 0)
      if (word == w_allocate) allocating = 1
      call take_name(name)
      if (meaning(name) == 0) call error('unknown name')
      call variable(meaning(name))
      if (word == w_allocate) then
        if (allocating == 1) call error('size expected')
      else
        if (x_size >= 0 .or. x /= x_place) call error('allocatable array expected')
        call to_address()
        count = count + 1
        if (word == w_deallocate) call clear_pair()
        if (word == w_move_alloc .and. count == 1) call out_line('push t0')
        if (word == w_move_alloc .and. count == 2) then
          call out_line('copy t2 t0')
          call out_line('pop t0')
          call out_line('push t0')
          call out_line('set t1 10')
          call out_line('call x_copy')
          call out_line('pop t0')
          call clear_pair()
        end if
      end if
      if (is(')') == 0) call expect(',')
      call take(')')
    end do
    if (word == w_move_alloc .and. count /= 2) call error('two arrays expected')
  end subroutine memory_statement

  subroutine clear_pair()                        ! at t0
    call out_line('set t1 0')
    call out_line('store64 t1 t0 0')
    call out_line('store64 t1 t0 8')
  end subroutine clear_pair

  subroutine leave()                             ! the present procedure
    if (result_symbol /= 0) call memory('load64 t0 t', 7, place(result_symbol))
    call out_line('stack_from t7')
    call out_line('pop t7')
    call out_line('return')
  end subroutine leave

  recursive subroutine simple_statement()
    integer :: name, s
    call take_name(name)
    if (name == w_call) then
      call take_name(name)
      if (name == w_move_alloc) then
        call memory_statement(name)
      else
        call procedure_symbol(name, s)
        call arguments(s)
      end if
    else if (name == w_return) then
      call leave()
    else if (name == w_exit .or. name == w_cycle) then
      if (exit_label == 0) call error('no loop')
      if (name == w_exit) call out_number('jump l', exit_label)
      if (name == w_cycle) call out_number('jump l', cycle_label)
    else if (name == w_stop) then
      call expression()
      call to_value()
      call out_line('jump x_stop')
    else if (name == w_allocate .or. name == w_deallocate) then
      call memory_statement(name)
    else
      s = meaning(name)
      if (s == 0) call error('unknown name on the left')
      if (class(s) == c_constant) call error('a constant on the left')
      call variable(s)
      call expect('=')
      call assign()
    end if
  end subroutine simple_statement

  recursive subroutine block()                   ! up to a line with end, else, case or contains
    if (kind == k_line) call next_token()
    do while (is_word(w_end) == 0 .and. is_word(w_else) == 0 .and. is_word(w_case) == 0 .and. is_word(w_contains) == 0)
      call take_word(w_if)
      if (taken == 1) then
        call if_statement()
      else
        call take_word(w_do)
        if (taken == 1) then
          call do_statement()
        else
          call take_word(w_select)
          if (taken == 1) call select_statement()
          if (taken == 0) call simple_statement()
        end if
      end if
      call end_of_line()
    end do
  end subroutine block

  ! ====== Declarations ======

  subroutine constant(n)
    integer, intent(out) :: n
    call expression()
    if (x /= x_constant) call error('constant expected')
    n = x_number
  end subroutine constant

  subroutine type_specification(its_type, its_length)
    integer, intent(out) :: its_type, its_length
    its_type = t_integer
    its_length = 0
    call take_word(w_integer)
    if (taken == 1) then
      call take('(')
      if (taken == 0) return
      its_type = t_int64
      call next_token()
    else
      call take_word(w_logical)
      if (taken == 1) return
      call take_word(w_character)
      if (taken == 1) then
        its_type = t_text
        call expect('(')
        call expect_word(w_len)
        call expect('=')
        call take('*')
        its_length = -1
        if (taken == 0) call constant(its_length)
      else
        call expect_word(w_type)
        call expect('(')
        if (kind /= k_name) call error('name expected')
        its_type = meaning(value)
        if (its_type == 0) call error('unknown type')
        if (class(its_type) /= c_type) call error('no type')
        call next_token()
      end if
    end if
    call expect(')')
  end subroutine type_specification

  subroutine declaration(its_class)              ! one line
    integer, intent(in) :: its_class
    integer :: its_type, its_length, is_parameter, is_allocatable, is_out, name, s, count
    is_parameter = 0
    is_allocatable = 0
    is_out = 0
    call type_specification(its_type, its_length)
    call take(',')
    do while (taken == 1)
      call take_name(name)
      if (name == w_parameter) is_parameter = 1
      if (name == w_allocatable) is_allocatable = 1
      if (name == w_intent) then
        call expect('(')
        is_out = is_word(w_out)
        call next_token()
        call expect(')')
      else if (name /= w_parameter .and. name /= w_allocatable .and. name /= w_private .and. name /= w_public) then
        call error('unknown attribute')
      end if
      call take(',')
    end do
    call expect('::')
    taken = 1
    do while (taken == 1)
      call take_name(name)
      s = 0
      if (its_class == c_local .and. meaning(name) > scope_first) s = meaning(name)
      if (s == 0) call new_symbol(name, its_class, s)
      if (type_of(s) /= 0) call error('name used twice')
      type_of(s) = its_type
      length_of(s) = its_length
      count = 1
      call take('(')
      if (taken == 1) then
        call take(':')
        count = -1
        if (taken == 0) call constant(count)
        if (count == 0 .or. count < 0 .and. is_allocatable == 0 .and. class(s) /= c_argument) call error('unknown size')
        call expect(')')
        size_of(s) = count
      end if
      if (is_allocatable == 1 .and. size_of(s) >= 0) call error('allocatable needs (:)')
      if (its_type > t_text) then
        if (owns(its_type) == 1 .and. (class(s) == c_local .or. is_out == 1)) call error('allocatable components are not freed')
        if (owns(its_type) == 1 .and. class(s) == c_component) record_owns = 1
      end if
      if (is_allocatable == 1 .and. is_out == 1) call error('intent(inout) for an allocatable argument')
      if (is_allocatable == 1 .and. class(s) == c_component) record_owns = 1
      if (class(s) == c_argument) then
        if (its_type == t_text .and. size_of(s) == 0 .and. its_length >= 0) then           ! the argument is not shorter
          call memory('load64 t0 t', 7, place(s))
          call out_line('load64 t1 t0 8')
          call out_number('set t0 ', its_length)
          call out_line('add_number t1 1')
          call out_check('jump_outside t0 t1 c')
        end if
      else
        if (its_length < 0) call error('unknown length')
        if (is_parameter == 0 .or. its_type > t_int64 .or. size_of(s) /= 0) call new_place(s, count)
        call take('=')
        if (taken == 1) then
          if (its_class == c_component .or. its_class == c_local .and. is_parameter == 0) call error('no initial value here')
          call initial_value(s, is_parameter)
        else if (is_parameter == 1) then
          call error('value expected')
        else if (its_class == c_local .and. is_allocatable == 1) then
          call frame_address(place(s))
          call clear_pair()
        end if
      end if
      call take(',')
    end do
    call end_of_line()
  end subroutine declaration

  subroutine new_place(s, count)                 ! for this number of elements, or for a pair
    integer, intent(in) :: s, count
    integer :: its_bytes
    its_bytes = 16
    if (count > 0) then
      if (count > 100000000/bytes(type_of(s), length_of(s))) call error('array too large')
      its_bytes = (count*bytes(type_of(s), length_of(s)) + 7)/8*8
    end if
    if (class(s) == c_local) then
      call new_copy(its_bytes, place(s))
    else if (class(s) == c_static) then
      place(s) = globals
      globals = globals + its_bytes
    else
      place(s) = record_bytes
      record_bytes = record_bytes + its_bytes
    end if
    if (globals > 1000000000 .or. record_bytes > 1000000000) call error('too many bytes of variables')
  end subroutine new_place

  subroutine initial_value(s, is_parameter)      ! a constant, or code that assigns it
    integer, intent(in) :: s, is_parameter
    integer :: i, count
    if (unit_of(s) /= 0) call out_number(':i', starts)
    if (is_parameter == 1 .and. type_of(s) <= t_int64 .and. size_of(s) == 0) then
      call expression()
      if (x == x_constant) then
        place(s) = x_number
        class(s) = c_constant
      else
        call to_value()
        call new_place(s, 1)
        call variable(s)
        call memory('store64 t0 t', base, distance)
      end if
    else if (size_of(s) > 0) then
      call expect('[')
      count = size_of(s)
      do i = 0, count - 1
        size_of(s) = 0                           ! one element after the other as a variable
        call variable(s)
        size_of(s) = count
        distance = distance + i*bytes(type_of(s), length_of(s))
        call assign()
        if (i < count - 1) call expect(',')
      end do
      call expect(']')
    else
      call variable(s)
      call assign()
    end if
    if (unit_of(s) == 0) return
    starts = starts + 1
    call out_number('jump i', starts)
  end subroutine initial_value

  subroutine type_definition()                   ! behind the word type
    integer :: s, name
    call take(',')
    if (taken == 1) call next_token()            ! public or private
    call expect('::')
    call take_name(name)
    call new_symbol(name, c_type, s)
    call end_of_line()
    record_bytes = 0
    record_owns = 0
    do while (is_word(w_end) == 0)
      call declaration(c_component)
    end do
    size_of(s) = symbols - s
    length_of(s) = record_bytes
    owns(s) = record_owns
    call end_of(w_type)
    call take_name(name)
    call end_of_line()
  end subroutine type_definition

  subroutine use_statement()                     ! use NAME, only: a, b
    integer :: module_name, name, s
    call take(',')
    if (taken == 1) then                         ! use, intrinsic :: iso_fortran_env, only: int64
      call skip_line()
      return
    end if
    call take_name(module_name)
    call expect(',')
    call expect_word(w_only)
    taken = is(':')
    do while (taken == 1)
      call next_token()
      call take_name(name)
      do s = symbols, t_text + 1, -1
        if (symbol_name(s) == name .and. unit_of(s) == module_name .and. class(s) /= c_component) exit
      end do
      if (s <= t_text) call error('not in this module')
      meaning(name) = s
      taken = is(',')
    end do
    call end_of_line()
  end subroutine use_statement

  subroutine external_statement()
    integer :: name, s
    call expect('::')
    taken = 1
    do while (taken == 1)
      call take_name(name)
      call new_symbol(name, c_procedure, s)
      place(s) = 2
      call take(',')
    end do
    call end_of_line()
  end subroutine external_statement

  function is_declaration() result(r)            ! type can also be the name of a variable
    integer :: r
    r = 0
    if (is_word(w_type) == 1 .and. source(at) == ichar(' ') .and. source(at + 1) == ichar('=')) return
    if (kind == k_name .and. value >= w_integer .and. value <= w_type) r = 1
  end function is_declaration

  subroutine specification(its_class)            ! up to the first line that is no declaration
    integer, intent(in) :: its_class
    integer :: more, c
    more = 1
    do while (more == 1)
      c = source(at)
      if (is_declaration() == 1 .and. is_word(w_type) == 1 .and. c /= ichar('(')) then
        call next_token()
        call type_definition()
      else if (is_declaration() == 1) then
        call declaration(its_class)
      else if (is_word(w_use) == 1) then
        call next_token()
        call use_statement()
      else if (is_word(w_external) == 1) then
        call next_token()
        call external_statement()
      else if (is_word(w_implicit) == 1 .or. is_word(w_private) == 1 .or. is_word(w_public) == 1) then
        call skip_line()
      else
        more = 0
      end if
    end do
  end subroutine specification

  subroutine begin_body(label)                   ! the size of the frame is known at the end only
    integer, intent(out) :: label
    call new_label(label)
    call out_number(':l', label)
    exit_label = 0
  end subroutine begin_body

  subroutine end_body(label)
    integer, intent(in) :: label
    call out_line('push t7')
    call out_line('stack_to t7')
    call out_number('reserve ', frame)
    call out_number('jump l', label)
  end subroutine end_body

  subroutine procedure_unit()
    integer :: word, name, s, a, end_name, old_first, first, last, label, signature, result_name, i
    call take_word(w_recursive)
    word = value
    if (is_word(w_subroutine) == 0 .and. is_word(w_function) == 0) call error('procedure expected')
    call next_token()
    call take_name(name)
    s = meaning(name)
    if (s /= 0) then
      if (class(s) /= c_procedure .or. unit_of(s) /= unit .or. place(s) /= 0) s = 0
    end if
    if (s == 0) call new_symbol(name, c_procedure, s)
    place(s) = 1
    old_first = scope_first
    scope_first = symbols
    first = symbols + 1
    call expect('(')
    call take(')')
    do while (taken == 0)
      call take_name(a)
      call new_symbol(a, c_argument, i)
      if (is(')') == 0) call expect(',')
      call take(')')
    end do
    last = symbols
    do i = first, last                           ! the last one stands above the return address and the old t7
      place(i) = 16 + 8*(last - i)
    end do
    result_symbol = 0
    if (word == w_function) then
      call expect_word(w_result)
      call expect('(')
      call take_name(result_name)
      call new_symbol(result_name, c_local, result_symbol)
      call expect(')')
    end if
    frame = 0
    call end_of_line()
    call begin_body(label)
    call specification(c_local)
    signature = 1
    do i = first, last
      if (type_of(i) == 0) call error('an argument without a type')
      signature = mod(31*signature + argument_kind(type_of(i), size_of(i), length_of(i)), 60000011)
    end do
    if (length_of(s) == 0) length_of(s) = signature
    if (length_of(s) /= signature) call error('other arguments than before')
    if (word == w_function) then
      if (type_of(s) == 0) type_of(s) = type_of(result_symbol)
      if (type_of(s) /= type_of(result_symbol) .or. type_of(s) > t_int64) call error('another result than before')
    end if
    call block()
    call end_of(word)
    call take_name(end_name)
    if (end_name /= name) call error('another name than at the beginning')
    if (kind /= k_end) call end_of_line()
    call leave()
    call out_procedure(':', s)
    call end_body(label)
    call leave_scope(scope_first)
    scope_first = old_first
  end subroutine procedure_unit

  subroutine program_unit()
    integer :: word, name, label, i
    word = value
    if (is_word(w_module) == 0 .and. is_word(w_program) == 0) call error('module or program expected')
    call next_token()
    call take_name(unit)
    call end_of_line()
    scope_first = symbols
    frame = 0
    call specification(c_static)
    if (word == w_program) then
      frame = 0
      result_symbol = 0
      call begin_body(label)
      call block()
      call leave()
      call out_line(':main')
      call end_body(label)
    end if
    call take_word(w_contains)
    if (taken == 1) call end_of_line()
    do while (is_word(w_end) == 0)
      call procedure_unit()
    end do
    call end_of(word)
    call take_name(name)
    if (name /= unit) call error('another name than at the beginning')
    do i = scope_first + 1, symbols
      if (class(i) == c_procedure .and. place(i) == 0) then
        value = symbol_name(i)
        kind = k_name
        call error('unknown procedure')
      end if
    end do
    kind = k_line
    call next_token()
    do i = 1, names
      meaning(i) = 0
    end do
  end subroutine program_unit

end program f1
