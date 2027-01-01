! Sums in lanes for each number of rounds, with what follows the loop
program sums
  use, intrinsic :: iso_fortran_env, only: real64, real32, int64
  implicit none
  integer, parameter :: most = 40
  real(real64) :: x(most), y(most), s, t
  real(real32) :: f(most), fs
  integer :: p(most), n, i, k, is, last
  integer(int64) :: wide
  complex(real64) :: z(most), c
  logical :: is_right
  is_right = .true.
  do i = 1, most
    x(i) = i; y(i) = 2*i - 7; f(i) = 3*i; p(i) = i*i - 11; z(i) = cmplx(i, 1 - i, real64)
  end do
  do n = 0, most
    call expect(dot(n, x, y) == sum([(i*(2*i - 7), i=1, n)]), 1)
    call expect(two(n, x, y) == sum([(i*(2*i - 7) + 1000*i, i=1, n)]), 2)
    call expect(nint(short(n, f)) == 5 + sum([(3*i, i=1, n)]), 3)
    call expect(whole(n, p) == 7 + sum([(i*i - 11, i=1, n)]), 4)
    call expect(widened(n, p) == sum([(int(i*i - 11, int64)*3, i=1, n)]), 5)
    c = mixed(n, x, z)
    call expect(c == cmplx(sum([(i*i, i=1, n)]), sum([(i*(1 - i), i=1, n)]), real64), 6)
    call minus(n, x, s, last)
    call expect(s == 100 - sum([(i, i=1, n)]) .and. last == n + 1, 7)
    call expect(nested(n, x, y) == 3*sum([(i*(2*i - 7), i=1, n)]), 8)
    call expect(positive(n, y) == sum([(max(2*i - 7, 0), i=1, n)]), 10)
    s = 0
    do k = 1, n
      t = s
      s = s + x(k)*y(k)
    end do
    if (n > 0) call expect(s - t == n*(2*n - 7), 9)
  end do
  if (is_right) print '(a)', 'sums are right'
contains
  subroutine expect(is_fine, what)
    logical, intent(in) :: is_fine
    integer, intent(in) :: what
    if (.not. is_fine) print '(a,2(1x,i0))', 'wrong', what, n
    if (.not. is_fine) is_right = .false.
  end subroutine expect
  function dot(n, x, y) result(s)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*), y(*)
    real(real64) :: s
    integer :: i
    s = 0
    do i = 1, n
      s = s + x(i)*y(i)
    end do
  end function dot
  function two(n, x, y) result(r)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*), y(*)
    real(real64) :: r, s, t
    integer :: i
    s = 0
    t = 0
    do i = 1, n
      s = s + x(i)*y(i)
      t = t + x(i)
    end do
    r = s + 1000*t
  end function two
  function short(n, x) result(s)
    integer, intent(in) :: n
    real(real32), intent(in) :: x(*)
    real(real32) :: s
    integer :: i
    s = 5
    do i = 1, n
      s = s + x(i)
    end do
  end function short
  function whole(n, x) result(s)
    integer, intent(in) :: n, x(*)
    integer :: s, i
    s = 7
    do i = 1, n
      s = s + x(i)
    end do
  end function whole
  function widened(n, x) result(s)
    integer, intent(in) :: n, x(*)
    integer(int64) :: s
    integer :: i
    s = 0
    do i = 1, n
      s = s + int(x(i), int64)*3
    end do
  end function widened
  function mixed(n, x, z) result(s)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*)
    complex(real64), intent(in) :: z(*)
    complex(real64) :: s
    integer :: i
    s = 0
    do i = 1, n
      s = s + x(i)*z(i)
    end do
  end function mixed
  subroutine minus(n, x, s, last)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*)
    real(real64), intent(out) :: s
    integer, intent(out) :: last
    s = 100
    do last = 1, n
      s = s - x(last)
    end do
  end subroutine minus
  function positive(n, x) result(s)                  ! with a branch in each round
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*)
    real(real64) :: s
    integer :: i
    s = 0
    if (n < 1) return
    do i = 1, n
      if (x(i) > 0) s = s + x(i)
    end do
  end function positive
  function nested(n, x, y) result(s)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(*), y(*)
    real(real64) :: s
    integer :: i, k
    s = 0
    do k = 1, 3
      do i = 1, n
        s = s + x(i)*y(i)
      end do
    end do
  end function nested
end program sums
