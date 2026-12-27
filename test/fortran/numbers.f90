! 64-bit integers, logical values, intrinsic functions, constant expressions.
program numbers
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  external :: put_byte
  integer(int64), parameter :: big = 9223372036854775807_int64, down = -4000000000_int64, few = 12
  integer, parameter :: size_of_table = (2 + 3)*4 - 6/4, most = 2147483647, table(4) = [1, -2, size_of_table, most]
  integer(int64), parameter :: wide_table(2) = [1_int64, -1_int64]
  logical, parameter :: yes = .true.
  integer(int64) :: a, b, hash
  integer :: i, j, k(size_of_table)
  logical :: p, q, flags(3)
  call show(big)
  call show(down)
  call show(few + wide_table(2))
  a = 3
  b = a*4000000000_int64 - 1
  call show(b)
  call show(-b/7)
  call show(mod(-b, 7_int64))
  i = int(mod(b, 1000_int64))
  call show(int(i, int64))
  call show(b + i)
  call show(int(table(4), int64) + 1)
  hash = 0
  do i = 1, 20
    hash = iand(ieor(hash*31, int(i*i, int64)), 4294967295_int64)
  end do
  call show(hash)
  call show(ishft(hash, 20))
  call show(ishft(-1_int64, -60))
  call show(ishft(hash, 64))
  call show(ishft(hash, -64))
  call show(ior(ishft(1_int64, 40), 5_int64))
  call show32(ishft(-1, -28))
  call show32(ishft(1, 31))
  call show32(ishft(255, -3))
  call show32(ior(iand(12, 10), ieor(1, 3)))
  call show32(abs(-5) + abs(6))
  call show(abs(down))
  call show32(min(4, 2, 9) + max(4, -2, 9, 1)*100)
  call show(max(a, b))
  call show32(-7/2)
  call show32(mod(-7, 2))
  call show32(2 - 3 - 4*5/3)
  call show32(-2*3 + 1)
  p = .true.
  q = b < a
  flags(1) = p .and. .not. q
  flags(2) = p .eqv. q
  flags(3) = p .neqv. (q .or. yes)
  do i = 1, 3
    if (flags(i)) call show32(i)
    if (.not. flags(i)) call show32(-i)
  end do
  if (b > 5 .and. (a == 3 .or. b == 4)) call show(a)
  if (even(4) .and. .not. even(7)) call show32(47)
  do i = 1, size(k)
    k(i) = i*table(2)
  end do
  call show32(k(size_of_table) + size(k))
  call swap(k(1), k(2))
  call show32(k(1) - k(2))
  call set(a)
  call show(a)
  select case (a)
  case (:-10000000000_int64)
    call show32(1)
  case (-9999999999_int64:0_int64)
    call show32(2)
  case default
    call show32(3)
  end select
  do i = -2, 12
    select case (i)
    case (:-1)
      j = 1
    case (0, 5, 7:9)
      j = 2
    case (size_of_table - 8:)
      j = 3
    case default
      j = 4
    end select
    call show32(j)
  end do
contains
  recursive subroutine show(n)
    integer(int64), intent(in) :: n
    call digits(n)
    call put_byte(10)
  end subroutine show
  subroutine show32(n)
    integer, intent(in) :: n
    call show(int(n, int64))
  end subroutine show32
  recursive subroutine digits(n)
    integer(int64), intent(in) :: n
    if (n < 0) call put_byte(ichar('-'))
    if (abs(n/10) > 0) call digits(abs(n/10))
    call put_byte(ichar('0') + int(abs(mod(n, 10_int64))))
  end subroutine digits
  function even(n) result(r)
    integer, intent(in) :: n
    logical :: r
    r = mod(n, 2) == 0
  end function even
  subroutine swap(x, y)
    integer, intent(inout) :: x, y
    integer :: z
    z = x
    x = y
    y = z
  end subroutine swap
  subroutine set(x)
    integer(int64), intent(out) :: x
    x = -9999999999_int64
  end subroutine set
end program numbers
