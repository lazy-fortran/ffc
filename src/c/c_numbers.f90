! Values of constants as they are written in C (N1570, 6.4.4 and 6.4.5). Calculated with integers only.
module c_numbers
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, put_byte_to
  use c_words, only: words
  use ir, only: t_i32, t_i64, t_u32, t_u64, t_f32, t_f64
  use real_numbers, only: read_decimal
  implicit none
  private
  public :: digit_value, read_integer, read_character, read_real, read_text, is_real_number, &
            sum_of, difference_of, product_of, is_below, quotient_of, shifted_right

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

  subroutine read_real(name, value, type, correct)
    integer, intent(in) :: name
    integer(int64), intent(out) :: value             ! the bits of the number, of type f64 also for f32
    integer, intent(out) :: type
    logical, intent(out) :: correct
    integer :: at, last
    last = words%first(name + 1) - 1
    call read_decimal(words%text%c, words%first(name), last, value, at)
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
  end subroutine read_real

end module c_numbers
