! Loops over sections: strides, both directions, overlaps and limits that only the running program knows.
module section_loops
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64
  implicit none
contains
  subroutine plain(a, b)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: b(:)
    a = a + b*2
  end subroutine plain
  subroutine copy(a, b)
    real(real64), intent(inout) :: a(:)
    real(real64), intent(in) :: b(:)
    a = b
  end subroutine copy
  subroutine part(a, i, j)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: i, j
    a(i:j) = a(i:j)*3 - 1
  end subroutine part
  integer function up(a, i, j)
    integer, intent(in) :: a(:), i, j
    integer :: k
    up = 0
    k = i
    do while (k <= j)
      up = up + a(k)
      k = k + 1
    end do
    up = up*100 + k
  end function up
  subroutine moved(a, d)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: d
    a(1 + d:50 + d) = a(1:50)
    a(1:50) = a(1 + d:50 + d)
  end subroutine moved
end module section_loops
program sections
  use section_loops
  implicit none
  integer :: a(200), b(200), n, i, s
  real(real64) :: x(60), y(200)
  a = [(i*7 - 300, i = 1, 200)]
  b = [(i*i, i = 1, 200)]
  y = [(i*0.5d0, i = 1, 200)]
  x = -1
  s = 0
  do n = 0, 45
    call plain(a(1:n), b(3:n + 2))
    call plain(a(1:2*n:2), b(n + 1:4*n:3))
    call plain(a(n:1:-1), b(1:n))
    call copy(x(1:n), y(n + 1:2*n))
    call copy(x(n:1:-1), y(1:4*n:4))
    call part(a, n + 1, 2*n)
    s = ieor(s*3, up(a, 5, n))
    s = ieor(s*3, up(a(1:n:1), 1, n))
    call moved(a, n)
  end do
  print '(10i12)', a
  print '(10f8.2)', x
  print *, s
end program sections
