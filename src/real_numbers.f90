! Decimal numbers and integers as the bits of real numbers, calculated with integers only. C and Fortran use it.
module real_numbers
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: read_decimal, real_of_integer, real_to_single

  integer, parameter :: digit_limit = 1200
  integer(int64), parameter :: two52 = 4503599627370496_int64

contains

  ! Digits with a point and an exponent behind e or d. behind: the first character that does not belong to them.
  ! The number is 0.d1 d2 d3 ... times 10**point. It is halved or doubled, exactly, until its integer part has 53 bits
  subroutine read_decimal(text, first, last, value, behind)
    character(len=1), intent(in) :: text(:)
    integer, intent(in) :: first, last
    integer(int64), intent(out) :: value             ! the bits of the number with 64 bits
    integer, intent(out) :: behind
    integer :: digit(digit_limit)
    integer :: count, point, at, exponent, sign, power
    logical :: is_fraction
    at = first
    count = 0
    point = 0
    is_fraction = .false.
    do while (at <= last)
      if (text(at) == '.') then
        is_fraction = .true.
      else if (is_digit(text(at))) then
        if (count > 0 .or. text(at) /= '0') then
          if (count < 800) then
            count = count + 1
            digit(count) = ichar(text(at)) - ichar('0')
          else if (text(at) /= '0') then
            digit(count) = max(digit(count), 1)      ! it can only decide between two neighbours
          end if
          if (.not. is_fraction) point = point + 1
        else if (is_fraction) then
          point = point - 1
        end if
      else
        exit
      end if
      at = at + 1
    end do
    exponent = 0
    if (at <= last) then
      if (index('eEdD', text(at)) > 0) then
        at = at + 1
        sign = 1
        if (at <= last) then
          if (text(at) == '-') sign = -1
          if (text(at) == '-' .or. text(at) == '+') at = at + 1
        end if
        do while (at <= last)
          if (.not. is_digit(text(at))) exit
          exponent = min(10*exponent + ichar(text(at)) - ichar('0'), 100000)
          at = at + 1
        end do
        exponent = sign*exponent
      end if
    end if
    behind = at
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
  end subroutine read_decimal

  function is_digit(c) result(answer)
    character(len=1), intent(in) :: c
    logical :: answer
    answer = ichar(c) >= ichar('0') .and. ichar(c) <= ichar('9')
  end function is_digit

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
    if (negative) value = ior(value, ishft(1_int64, 63))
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

end module real_numbers
