! Division by constants, choices without jumps and conditions with .and. against the same with values known only at run time.
program numbers_divided
  use, intrinsic :: iso_fortran_env, only: int32, int64
  implicit none
  integer, parameter :: edges(17) = [0, 1, 2, 3, 6, 7, 9, 31, 32, 33, 640, 641, 65535, 1073741824, 2147483646, 2147483647, 12345678]
  integer :: i, x, wrong
  integer(int64) :: sum
  wrong = 0
  sum = 0
  do i = 1, size(edges)
    call check(edges(i))
    call check(-edges(i))
  end do
  call check(-huge(1) - 1)
  x = 1
  do i = 1, 3000
    x = int(modulo(x*48271_int64, 2147483647_int64))
    call check(merge(x, -x, modulo(i, 2) == 0))
  end do
  print *, wrong, sum
  call check_long(9223372036854775807_int64)
  call check_long(-9223372036854775807_int64)
  call check_long(-1025_int64)
  print *, wrong
  call overlaps()
contains
  subroutine check(n)
    integer, intent(in) :: n
    integer :: q(16), d(8), k
    d = [3, 5, 7, 10, 32, 641, 1073741824, 2147483647]
    q = [n/3, n/5, n/7, n/10, n/32, n/641, n/1073741824, n/2147483647, &
         mod(n, 3), mod(n, 5), mod(n, 7), mod(n, 10), mod(n, 32), mod(n, 641), mod(n, 1073741824), mod(n, 2147483647)]
    do k = 1, 8
      if (q(k) /= n/given(d(k))) wrong = wrong + 1
      if (q(k + 8) /= mod(n, given(d(k)))) wrong = wrong + 1
      sum = sum + q(k) + 3*q(k + 8)
    end do
    if (modulo(n, 32) /= modulo(n, given(32))) wrong = wrong + 1
    if (iand(n, 255)/10 /= iand(n, 255)/given(10)) wrong = wrong + 1
    k = min(max(n, -100), 200)
    if (n < -100 .and. k /= -100 .or. n > 200 .and. k /= 200 .or. n >= -100 .and. n <= 200 .and. k /= n) wrong = wrong + 1
    sum = sum + k
  end subroutine check
  subroutine check_long(n)
    integer(int64), intent(in) :: n
    integer(int64) :: d
    d = given(1024)
    if (n/1024 /= n/d .or. mod(n, 1024_int64) /= mod(n, d)) wrong = wrong + 1
    d = given(10)
    if (n/10 /= n/d .or. mod(n, 10_int64) /= mod(n, d)) wrong = wrong + 1
  end subroutine check_long
  integer function given(n)
    integer, intent(in) :: n
    integer, volatile :: hidden
    hidden = n
    given = hidden
  end function given

  subroutine overlaps()                              ! what the language allows to share memory has to be read again
    integer, target :: a(6)
    integer, pointer :: p(:), q
    integer, allocatable :: b(:), c(:)
    integer :: k, total
    a = [1, 2, 3, 4, 5, 6]
    p => a(2:6)
    q => a(3)
    total = 0
    do k = 1, 5
      p(k) = p(k) + q
      total = total + q + a(k)
    end do
    do k = 1, 5                                      ! a(3) is reached by p, too
      total = total + a(3)
      p(k) = k
      total = total + a(3)
    end do
    print *, a, total
    call change(a, p)
    print *, a
    allocate (b(3))
    b = [7, 8, 9]
    do k = 1, 3                                      ! the memory of b belongs to c and comes back
      b(k) = b(k) + k
      call move_alloc(b, c)
      c(k) = 2*c(k)
      call move_alloc(c, b)
      total = total + b(k)
    end do
    print *, b, total
    associate (first => b(1))
      do k = 1, 3
        b(1) = b(1) + k
        total = total + first
      end do
    end associate
    print *, total
    call share()
    call pass(b, total)
    print *, b, total
  end subroutine overlaps

  subroutine pass(b, total)                          ! the same memory under another name, without a loop
    integer, allocatable, intent(inout) :: b(:)
    integer, intent(out) :: total
    integer, allocatable :: c(:)
    total = b(1)
    call move_alloc(b, c)
    c(1) = 2*c(1) + 1
    call move_alloc(c, b)
    total = 100*total + b(1)
  end subroutine pass

  subroutine change(x, y)
    integer, intent(inout), target :: x(:)
    integer, intent(inout), pointer :: y(:)
    integer :: k
    do k = 1, size(y)
      y(k) = x(1) + k
      x(1) = x(1) + y(1)
    end do
  end subroutine change

  subroutine share()
    integer :: whole(4), part(4), k, total
    equivalence (whole(2), part(1))
    whole = 1
    total = 0
    do k = 1, 3
      whole(k + 1) = whole(k + 1) + k
      total = total + part(k) + part(1)
    end do
    print *, whole, total
  end subroutine share
end program numbers_divided
