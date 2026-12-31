!> The value of a condition of the preprocessor, whose macros are already replaced: whole numbers with 64 bits, as in C
module condition_values
  use, intrinsic :: iso_fortran_env, only: int64
  use c_numbers, only: sum_of, difference_of, product_of, is_below, quotient_of, shifted_right, digit_value
  implicit none
  private
  public :: find_value

  integer, parameter :: longest = 3
  character(len=*), parameter :: symbols(28) = [character(len=longest) :: '||', '&&', '<<', '>>', '<=', '>=', '==', '!=', &
    '|', '^', '&', '<', '>', '+', '-', '*', '/', '%', '?', ':', ',', '(', ')', '!', '~', '=', '#', '.']
  integer, parameter :: levels(18) = [1, 2, 8, 8, 7, 7, 6, 6, 3, 4, 5, 7, 7, 9, 9, 10, 10, 10]     ! of the operators, first those that wait

  character(len=:), allocatable :: s, trouble
  character(len=:), allocatable :: word              ! the next symbol, number, name or text. Empty at the end
  integer :: at                                      ! behind it

contains

  subroutine find_value(condition, value, mistake)
    character(len=*), intent(in) :: condition
    integer(int64), intent(out) :: value
    character(len=:), allocatable, intent(out) :: mistake     !! empty: none
    logical :: unsigned
    s = condition//' '
    trouble = ''
    at = 1
    call read_word()
    call read_list(value, unsigned, .true.)
    if (word == ')') call complain('missing ''('' in expression')
    if (word == ':') call complain(''':'' without preceding ''?''')
    if (word /= '') call complain('missing binary operator before token '''//word//'''')
    mistake = trouble
  end subroutine find_value

  subroutine complain(message)                       ! the first one counts
    character(len=*), intent(in) :: message
    if (trouble == '') trouble = message
  end subroutine complain

  subroutine read_word()
    integer :: first, i
    first = at - 1 + verify(s(at:)//'?', ' '//achar(9)//achar(11)//achar(12)//achar(13))
    word = ''
    at = first
    if (first > len(s)) return
    if (is_part_of_name(s(first:first))) then
      do while (is_part_of_name(s(at:at)) .or. s(at:at) == '.')        ! the last one is a blank
        at = at + 1
      end do
      word = s(first:at - 1)
    else if (scan(s(first:first), '''"') > 0) then
      at = first + 1
      do while (at < len(s) .and. s(at:at) /= s(first:first))
        if (s(at:at) == '\') at = at + 1
        at = at + 1
      end do
      at = min(at + 1, len(s))
      word = trim(s(first:at - 1))
    else
      word = s(first:first)
      do i = 1, 8
        if (s(first:min(first + 1, len(s))) == symbols(i)) word = trim(symbols(i))
      end do
      at = first + len(word)
    end if
  end subroutine read_word

  pure logical function is_part_of_name(c)
    character(len=1), intent(in) :: c
    is_part_of_name = c >= 'a' .and. c <= 'z' .or. c >= 'A' .and. c <= 'Z' .or. c >= '0' .and. c <= '9' .or. c == '_' .or. c == '$'
  end function is_part_of_name

  recursive subroutine read_list(value, unsigned, counts)    ! a, b. counts: the value is needed, so that 1/0 is a mistake
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    logical, intent(in) :: counts
    call read_choice(value, unsigned, counts)
    do while (word == ',')
      call read_word()
      call read_choice(value, unsigned, counts)
    end do
  end subroutine read_list

  recursive subroutine read_choice(value, unsigned, counts)
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    logical, intent(in) :: counts
    integer(int64) :: yes, no
    logical :: is_true, no_unsigned
    call read_operation(1, value, unsigned, counts)
    if (word /= '?') return
    is_true = value /= 0
    call read_word()
    call read_list(yes, unsigned, counts .and. is_true)
    if (word /= ':') call complain('''?'' without following '':''')
    call read_word()
    call read_choice(no, no_unsigned, counts .and. .not. is_true)
    unsigned = unsigned .or. no_unsigned
    value = merge(yes, no, is_true)
  end subroutine read_choice

  integer function level_of_word()                   ! 0: no operator between two values
    integer :: i
    level_of_word = 0
    do i = 1, size(levels)
      if (word == symbols(i)) level_of_word = levels(i)
    end do
  end function level_of_word

  recursive subroutine read_operation(lowest, value, unsigned, counts)
    integer, intent(in) :: lowest
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    logical, intent(in) :: counts
    character(len=:), allocatable :: operator
    integer(int64) :: right
    logical :: right_unsigned, right_counts
    integer :: level
    call read_single(value, unsigned, counts)
    do
      level = level_of_word()
      if (level < lowest) return
      operator = word
      call read_word()
      right_counts = counts
      if (operator == '&&') right_counts = counts .and. value /= 0
      if (operator == '||') right_counts = counts .and. value == 0
      call read_operation(level + 1, right, right_unsigned, right_counts)
      if (operator /= '<<' .and. operator /= '>>') unsigned = unsigned .or. right_unsigned
      call calculate(operator, value, right, unsigned, right_unsigned, counts)
    end do
  end subroutine read_operation

  subroutine calculate(operator, a, b, unsigned, right_unsigned, counts)
    character(len=*), intent(in) :: operator
    integer(int64), intent(inout) :: a
    integer(int64), intent(in) :: b
    logical, intent(inout) :: unsigned
    logical, intent(in) :: right_unsigned, counts
    logical :: is_true
    select case (operator)
    case ('*')
      a = product_of(a, b)
    case ('/', '%')
      if (b == 0) then
        if (counts) call complain('division by zero in #if')
        a = 0
      else if (operator == '/') then
        a = quotient_of(a, b, unsigned)
      else
        a = difference_of(a, product_of(quotient_of(a, b, unsigned), b))
      end if
    case ('+')
      a = sum_of(a, b)
    case ('-')
      a = difference_of(a, b)
    case ('<<', '>>')
      if ((operator == '<<') .eqv. (b >= 0 .or. right_unsigned)) then
        a = shifted_left(a, magnitude(b, right_unsigned))
      else
        a = shifted_right(a, magnitude(b, right_unsigned), unsigned)
      end if
    case ('&')
      a = iand(a, b)
    case ('|')
      a = ior(a, b)
    case ('^')
      a = ieor(a, b)
    case default
      select case (operator)
      case ('||')
        is_true = a /= 0 .or. b /= 0
      case ('&&')
        is_true = a /= 0 .and. b /= 0
      case ('==')
        is_true = a == b
      case ('!=')
        is_true = a /= b
      case ('<')
        is_true = is_below(a, b, unsigned)
      case ('>')
        is_true = is_below(b, a, unsigned)
      case ('<=')
        is_true = .not. is_below(b, a, unsigned)
      case default
        is_true = .not. is_below(a, b, unsigned)
      end select
      a = merge(1, 0, is_true)
      unsigned = .false.
    end select
  end subroutine calculate

  pure integer function magnitude(b, unsigned)       ! of a shift, 64 for all that shifts everything out
    integer(int64), intent(in) :: b
    logical, intent(in) :: unsigned
    magnitude = 64
    if (b > -64 .and. b < 64 .and. (b >= 0 .or. .not. unsigned)) magnitude = int(abs(b))
  end function magnitude

  pure integer(int64) function shifted_left(a, n)
    integer(int64), intent(in) :: a
    integer, intent(in) :: n
    shifted_left = 0
    if (n < 64) shifted_left = ishft(a, n)
  end function shifted_left

  recursive subroutine read_single(value, unsigned, counts)
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    logical, intent(in) :: counts
    character(len=1) :: first
    value = 0
    unsigned = .false.
    if (word == '') then
      call complain('#if with no expression or an operator without its value')
      return
    end if
    first = word(1:1)
    if (word == '(') then
      call read_word()
      call read_list(value, unsigned, counts)
      if (word /= ')') call complain('missing '')'' in expression')
      call read_word()
    else if (index('+-!~', first) > 0 .and. len(word) == 1) then
      call read_word()
      call read_single(value, unsigned, counts)
      if (first == '-') value = difference_of(0_int64, value)
      if (first == '~') value = not(value)
      if (first == '!') then
        value = merge(1, 0, value == 0)
        unsigned = .false.
      end if
    else if (first >= '0' .and. first <= '9') then
      call read_number(word, value, unsigned)
      call read_word()
    else if (first == '''') then
      call read_letters(word(2:len(word) - 1), value)
      call read_word()
    else if (is_part_of_name(first)) then            ! what is no macro counts as 0
      call read_word()
    else
      call complain('token '''//word//''' is not valid in preprocessor expressions')
      word = ''
    end if
  end subroutine read_single

  subroutine read_number(digits, value, unsigned)
    character(len=*), intent(in) :: digits
    integer(int64), intent(out) :: value
    logical, intent(out) :: unsigned
    integer :: base, i, d
    base = 10
    i = 1
    value = 0
    if (digits(1:1) == '0') base = 8
    if (len(digits) > 2) then
      if (digits(:2) == '0x' .or. digits(:2) == '0X') base = 16
      if (digits(:2) == '0b' .or. digits(:2) == '0B') base = 2
      if (base == 16 .or. base == 2) i = 3
    end if
    do while (i <= len(digits))
      d = digit_value(digits(i:i))
      if (d >= merge(16, 10, base == 16)) exit
      if (d >= base) call complain('invalid digit "'//digits(i:i)//'" in constant')
      value = sum_of(product_of(value, int(base, int64)), int(d, int64))
      i = i + 1
    end do
    unsigned = value < 0 .or. scan(digits(i:), 'uU') > 0
    if (scan(digits(i:), '.eEpP') > 0) then
      call complain('floating constant in preprocessor expression')
    else if (verify(digits(i:), 'uUlLzZ') > 0 .or. len(digits) - i > 2) then
      call complain('invalid suffix "'//digits(i:)//'" on integer constant')
    end if
  end subroutine read_number

  subroutine read_letters(letters, value)            ! 'ab' is 256*'a' + 'b'
    character(len=*), intent(in) :: letters
    integer(int64), intent(out) :: value
    integer :: i, k, code
    value = 0
    if (letters == '') call complain('empty character constant')
    i = 1
    do while (i <= len(letters))
      code = iachar(letters(i:i))
      if (letters(i:i) == '\' .and. i < len(letters)) then
        i = i + 1
        k = index('abtnvfr', letters(i:i))
        if (k > 0) code = 6 + k                      ! \a to \r
        if (k == 0) code = iachar(letters(i:i))
        if (letters(i:i) >= '0' .and. letters(i:i) <= '7') then
          code = 0
          do k = i, min(i + 2, len(letters))
            if (letters(k:k) < '0' .or. letters(k:k) > '7') exit
            code = 8*code + iachar(letters(k:k)) - 48
          end do
          i = k - 1
        end if
      end if
      value = 256*iand(value, 8388607_int64) + code
      i = i + 1
    end do
    if (len(letters) == 1 .and. value > 127) value = value - 256
  end subroutine read_letters

end module condition_values
