! Values of constants as they are written in C (N1570, 6.4.4 and 6.4.5). Calculated with integers only.
module c_numbers
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, put_byte_to
  use c_words, only: words
  use ir, only: t_i32, t_i64, t_u32, t_u64, t_f32, t_f64
  implicit none
  private
  public :: read_integer, read_character, read_real, read_text, real_of_integer, real_to_single, is_real_number, &
            sum_of, difference_of, product_of, is_below, quotient_of, shifted_right

  integer, parameter :: digit_limit = 1200
  integer(int64), parameter :: two52 = 4503599627370496_int64

contains

  ! Arithmetic with 64 bits, in which only the low 64 bits of a result count

  function sum_of(a, b) result(r)
    integer(int64), intent(in) :: a, b
    integer(int64) :: r, low
    low = iand(a, 4294967295_int64) + iand(b, 4294967295_int64)
    r = ishft(a, -32) + ishft(b, -32) + ishft(low, -32)
    r = ior(ishft(r, 32), iand(low, 4294967295_int64))
  end function sum_of

  function difference_of(a, b) result(r)
    integer(int64), intent(in) :: a, b
    integer(int64) :: r
    r = sum_of(sum_of(a, -1 - b), 1_int64)
  end function difference_of

  function product_of(a, b) result(r)
    integer(int64), intent(in) :: a, b
    integer(int64) :: r, part
    integer :: i
    r = 0
    do i = 0, 48, 16
      part = iand(ishft(a, -i), 65535_int64)
      r = sum_of(r, ishft(part*iand(b, 4294967295_int64), i))
      if (i < 32) r = sum_of(r, ishft(part*ishft(b, -32), i + 32))
    end do
  end function product_of

  function is_below(a, b, unsigned) result(r)
    integer(int64), intent(in) :: a, b
    logical, intent(in) :: unsigned
    logical :: r
    r = a < b
    if (unsigned .and. (a < 0 .neqv. b < 0)) r = b < 0
  end function is_below

  function quotient_of(a, b, unsigned) result(r)     ! b is not 0
    integer(int64), intent(in) :: a, b
    logical, intent(in) :: unsigned
    integer(int64) :: r
    if (.not. unsigned .and. b == -1) then
      r = difference_of(0_int64, a)
    else if (.not. unsigned .or. (a >= 0 .and. b > 0)) then
      r = a/b
    else if (b < 0) then
      r = 1
      if (is_below(a, b, .true.)) r = 0
    else
      r = ishft(ishft(a, -1)/b, 1)
      if (.not. is_below(difference_of(a, product_of(r, b)), b, .true.)) r = r + 1
    end if
  end function quotient_of

  function shifted_right(a, n, unsigned) result(r)
    integer(int64), intent(in) :: a
    integer, intent(in) :: n
    logical, intent(in) :: unsigned
    integer(int64) :: r
    r = ishft(a, -n)
    if (a < 0 .and. .not. unsigned) r = -1 - ishft(-1 - a, -n)
  end function shifted_right

  function digit_value(c) result(d)                  ! 99 for other characters
    character(len=1), intent(in) :: c
    integer :: d
    d = 99
    if (c >= '0' .and. c <= '9') d = ichar(c) - 48
    if (c >= 'a' .and. c <= 'f') d = ichar(c) - 87
    if (c >= 'A' .and. c <= 'F') d = ichar(c) - 55
  end function digit_value

  subroutine read_integer(name, value, type, correct)
    integer, intent(in) :: name
    integer(int64), intent(out) :: value
    integer, intent(out) :: type
    logical, intent(out) :: correct
    integer :: at, last, base, d, long, bits
    logical :: unsigned
    at = words%first(name)
    last = words%first(name + 1) - 1
    base = 10
    if (words%text%c(at) == '0') then
      base = 8
      if (at < last) then
        if (words%text%c(at + 1) == 'x' .or. words%text%c(at + 1) == 'X') then
          base = 16
          at = at + 2
        end if
      end if
    end if
    value = 0
    do while (at <= last)
      d = digit_value(words%text%c(at))
      if (d >= base) exit
      if (base == 10) then
        value = sum_of(product_of(value, 10_int64), int(d, int64))
      else if (base == 8) then
        value = ior(ishft(value, 3), int(d, int64))
      else
        value = ior(ishft(value, 4), int(d, int64))
      end if
      at = at + 1
    end do
    long = 0
    unsigned = .false.
    correct = .true.
    do while (at <= last)
      select case (words%text%c(at))
      case ('u', 'U')
        unsigned = .true.
      case ('l', 'L')
        long = long + 1
      case default
        correct = .false.
      end select
      at = at + 1
    end do
    bits = 64                                        ! the first type that holds the value (6.4.4.1)
    if (value >= 0 .and. ishft(value, -32) == 0) then
      bits = 32
      if (ishft(value, -31) == 0) bits = 31
    end if
    if (value >= 0 .and. bits == 64) bits = 63
    type = t_i32
    if (long > 0 .or. bits > 32) type = t_i64
    if (bits == 32 .and. base == 10 .and. .not. unsigned) type = t_i64
    if (bits == 32 .and. base /= 10 .and. long == 0) type = t_u32
    if (bits == 64) type = t_u64
    if (unsigned .and. type == t_i32) type = t_u32
    if (unsigned .and. type == t_i64) type = t_u64
  end subroutine read_integer

  ! One character of a text, behind a backslash if there is one
  subroutine read_escape(at, value)
    integer, intent(inout) :: at
    integer, intent(out) :: value
    integer :: count
    value = ichar(words%text%c(at))
    at = at + 1
    if (value /= 92) return
    value = ichar(words%text%c(at))
    at = at + 1
    select case (value)
    case (110)                                       ! n
      value = 10
    case (116)                                       ! t
      value = 9
    case (114)                                       ! r
      value = 13
    case (97)                                        ! a
      value = 7
    case (98)                                        ! b
      value = 8
    case (102)                                       ! f
      value = 12
    case (118)                                       ! v
      value = 11
    case (101)                                       ! e, of GNU
      value = 27
    case (120)                                       ! x and digits
      value = 0
      do while (digit_value(words%text%c(at)) < 16)
        value = iand(16*value + digit_value(words%text%c(at)), 255)
        at = at + 1
      end do
    case (48:55)
      value = value - 48
      do count = 2, 3
        if (digit_value(words%text%c(at)) > 7) exit
        value = iand(8*value + digit_value(words%text%c(at)), 255)
        at = at + 1
      end do
    end select
  end subroutine read_escape

  subroutine read_character(name, value)             ! 'a', 'ab' or L'a'
    integer, intent(in) :: name
    integer(int64), intent(out) :: value
    integer :: at, last, c, count
    at = words%first(name)
    last = words%first(name + 1) - 1
    if (words%text%c(at) == 'L') at = at + 1
    at = at + 1
    value = 0
    count = 0
    do while (at < last)
      call read_escape(at, c)
      value = iand(256*value + c, 4294967295_int64)
      count = count + 1
    end do
    if (count == 1 .and. value > 127) value = value - 256
    if (value > 2147483647) value = value - 4294967296_int64
  end subroutine read_character

  subroutine read_text(name, out)                    ! adds the bytes between the quotes
    integer, intent(in) :: name
    type(buffer), intent(inout) :: out
    integer :: at, last, c
    at = words%first(name)
    last = words%first(name + 1) - 1
    if (words%text%c(at) == 'L') at = at + 1
    at = at + 1
    do while (at < last)
      call read_escape(at, c)
      call put_byte_to(out, c)
    end do
  end subroutine read_text

  ! ------ Real numbers

  function is_real_number(name) result(r)
    integer, intent(in) :: name
    logical :: r
    integer :: i, first, last
    first = words%first(name)
    last = words%first(name + 1) - 1
    r = .false.
    if (first < last) then
      if (words%text%c(first + 1) == 'x' .or. words%text%c(first + 1) == 'X') return
    end if
    do i = first, last
      if (words%text%c(i) == '.' .or. words%text%c(i) == 'e' .or. words%text%c(i) == 'E') r = .true.
    end do
  end function is_real_number

  ! The number is 0.d1 d2 d3 ... times 10**point. It is halved or doubled, exactly, until its integer part has 53 bits
  subroutine read_real(name, value, type, correct)
    integer, intent(in) :: name
    integer(int64), intent(out) :: value             ! the bits of the number, of type f64 also for f32
    integer, intent(out) :: type
    logical, intent(out) :: correct
    integer :: digit(digit_limit)
    integer :: count, point, at, last, exponent, sign, power
    logical :: behind
    at = words%first(name)
    last = words%first(name + 1) - 1
    count = 0
    point = 0
    behind = .false.
    do while (at <= last)
      if (words%text%c(at) == '.') then
        behind = .true.
      else if (digit_value(words%text%c(at)) < 10) then
        if (count > 0 .or. words%text%c(at) /= '0') then
          if (count < 100) then
            count = count + 1
            digit(count) = digit_value(words%text%c(at))
          end if
          if (.not. behind) point = point + 1
        else if (behind) then
          point = point - 1
        end if
      else
        exit
      end if
      at = at + 1
    end do
    exponent = 0
    if (at <= last) then
      if (words%text%c(at) == 'e' .or. words%text%c(at) == 'E') then
        at = at + 1
        sign = 1
        if (words%text%c(at) == '-') sign = -1
        if (words%text%c(at) == '-' .or. words%text%c(at) == '+') at = at + 1
        do while (at <= last)
          if (digit_value(words%text%c(at)) > 9) exit
          exponent = min(10*exponent + digit_value(words%text%c(at)), 100000)
          at = at + 1
        end do
        exponent = sign*exponent
      end if
    end if
    type = t_f64
    correct = .true.
    do while (at <= last)
      if (words%text%c(at) == 'f' .or. words%text%c(at) == 'F') then
        type = t_f32
      else if (words%text%c(at) /= 'l' .and. words%text%c(at) /= 'L') then
        correct = .false.
      end if
      at = at + 1
    end do
    point = point + exponent
    value = 0
    if (count == 0 .or. point < -330) return
    if (point > 310) then
      value = 9218868437227405312_int64              ! infinite
      return
    end if
    power = 0
    do while (integer_part(digit, count, point) >= 2*two52)
      call halve(digit, count, point)
      power = power + 1
    end do
    do while (integer_part(digit, count, point) < two52 .and. power > -1074)
      call double(digit, count, point)
      power = power - 1
    end do
    value = integer_part(digit, count, point)
    if (rounds_up(digit, count, point, value)) value = value + 1
    call compose(value, power)
  end subroutine read_real

  subroutine compose(value, power)                   ! value * 2**power to bits, value up to 2**53
    integer(int64), intent(inout) :: value
    integer, intent(in) :: power
    integer :: p
    p = power
    if (value == 2*two52) then
      value = two52
      p = p + 1
    end if
    if (value < two52) return                        ! smaller than the normal numbers, power = -1074
    value = value - two52 + ishft(int(p + 1075, int64), 52)
    if (p + 1075 >= 2047) value = 9218868437227405312_int64
  end subroutine compose

  function integer_part(digit, count, point) result(n)
    integer, intent(in) :: digit(:), count, point
    integer(int64) :: n
    integer :: i
    n = 0
    if (point > 17) n = 100000000000000000_int64     ! large enough
    if (point > 17) return
    do i = 1, point
      n = 10*n
      if (i <= count) n = n + digit(i)
    end do
  end function integer_part

  function rounds_up(digit, count, point, n) result(r)       ! to the nearest, from the middle to the even one
    integer, intent(in) :: digit(:), count, point
    integer(int64), intent(in) :: n
    logical :: r
    integer :: i
    r = .false.
    if (point < 0 .or. point >= count) return
    r = digit(point + 1) > 5
    if (digit(point + 1) /= 5) return
    r = iand(n, 1_int64) == 1
    do i = point + 2, count
      if (digit(i) /= 0) r = .true.
    end do
  end function rounds_up

  subroutine halve(digit, count, point)
    integer, intent(inout) :: digit(:), count, point
    integer :: i, rest, d, out
    rest = 0
    out = 0
    do i = 1, count
      d = 10*rest + digit(i)
      rest = mod(d, 2)
      if (i == 1 .and. d < 2) then
        point = point - 1                            ! the first digit became 0 and is left out
        cycle
      end if
      out = out + 1
      digit(out) = d/2
    end do
    if (rest == 1 .and. out < digit_limit) then
      out = out + 1
      digit(out) = 5
    end if
    count = out
  end subroutine halve

  subroutine double(digit, count, point)
    integer, intent(inout) :: digit(:), count, point
    integer :: i, carry, d
    carry = 0
    do i = count, 1, -1
      d = 2*digit(i) + carry
      digit(i) = mod(d, 10)
      carry = d/10
    end do
    if (carry == 1) then
      do i = min(count, digit_limit - 1), 1, -1
        digit(i + 1) = digit(i)
      end do
      digit(1) = 1
      count = min(count + 1, digit_limit)
      point = point + 1
    end if
    do while (count > 1)
      if (digit(count) /= 0) exit
      count = count - 1
    end do
  end subroutine double

  subroutine real_of_integer(n, unsigned, value)     ! the bits of the f64 nearest to n
    integer(int64), intent(in) :: n
    logical, intent(in) :: unsigned
    integer(int64), intent(out) :: value
    integer(int64) :: rest
    integer :: power
    logical :: negative, lost
    negative = n < 0 .and. .not. unsigned
    value = n
    if (n == 0) return
    power = 0
    lost = .false.
    rest = 0
    if (n < 0) then                                  ! one halving without sign
      if (negative) value = -1 - n                   ! -n - 1, corrected by the bit below
      if (negative) then
        if (value == 9223372036854775807_int64) then
          value = 4611686018427387904_int64
          power = 1
        else
          value = value + 1
        end if
      else
        lost = iand(n, 1_int64) == 1
        value = ishft(n, -1)
        power = 1
        rest = 0
        if (lost) value = ior(value, 1_int64)        ! far below the last digit that is kept
        lost = .false.
      end if
    end if
    do while (value >= 2*two52)
      lost = lost .or. rest == 1
      rest = iand(value, 1_int64)
      value = ishft(value, -1)
      power = power + 1
    end do
    if (rest == 1 .and. (lost .or. iand(value, 1_int64) == 1)) value = value + 1
    do while (value < two52)
      value = 2*value
      power = power - 1
    end do
    call compose(value, power)
    if (negative) value = ior(value, -9223372036854775807_int64 - 1)
  end subroutine real_of_integer

  subroutine real_to_single(value, single)           ! bits of f64 to bits of f32
    integer(int64), intent(in) :: value
    integer(int64), intent(out) :: single
    integer(int64) :: fraction, rest, half
    integer :: exponent, shift
    exponent = int(iand(ishft(value, -52), 2047_int64)) - 1023 + 127
    fraction = iand(value, two52 - 1)
    if (exponent >= 1024 + 127) then                 ! infinite or no number
      single = 2139095040
      if (fraction /= 0) single = 2143289344
    else if (exponent >= 255) then
      single = 2139095040
    else if (exponent < -24) then
      single = 0
    else
      fraction = fraction + two52
      shift = 29
      if (exponent <= 0) shift = 30 - exponent
      half = ishft(1_int64, shift - 1)
      rest = iand(fraction, 2*half - 1)
      single = ishft(fraction, -shift)
      if (rest > half .or. (rest == half .and. iand(single, 1_int64) == 1)) single = single + 1
      if (exponent > 0) single = single - 8388608 + ishft(int(exponent, int64), 23)
    end if
    if (value < 0) single = single + 2147483648_int64
  end subroutine real_to_single

end module c_numbers
