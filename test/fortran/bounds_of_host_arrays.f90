! Arrays of a host whose first dimension is known and whose lower bounds differ, and extents below zero
module bounds_of_host_arrays_m
  implicit none
contains
  subroutine host(a, b, c, lda, n, s)
    integer, intent(in) :: lda, n
    real(8), intent(in) :: a(lda, *), b(0:lda - 1, -2:*), c(3:lda + 2, 2, 5:n + 4)
    real(8), intent(out) :: s(n)
    integer :: j
    do j = 1, n
      call column(j)
    end do
  contains
    recursive subroutine column(j)
      integer, intent(in) :: j
      integer :: i
      s(j) = 0
      if (j > 1000) call column(j - 1)
      do i = 1, lda
        s(j) = s(j) + i*a(i, j) + 2*b(i - 1, j - 3) - c(i + 2, 2, j + 4) + 3*c(i + 2, 1, j + 4)
      end do
    end subroutine column
  end subroutine host

  subroutine sizes(n, m, s)
    integer, intent(in) :: n, m
    integer, intent(out) :: s(6)
    real(8) :: w(n:m), z(n, m)
    character(m) :: text
    character(:), allocatable :: part
    w = 1
    z = 2
    text = 'abcdefgh'
    part = text(n + 3:m)
    s = [size(w), size(z, 1), size(z), len(text), len(part), nint(sum(w) + sum(z))]
  end subroutine sizes
end module bounds_of_host_arrays_m

program bounds_of_host_arrays
  use bounds_of_host_arrays_m
  implicit none
  integer, parameter :: lda = 7, n = 4
  real(8) :: a(lda, n), b(lda, n), c(lda, 2, n), s(n)
  integer :: i, k(6)
  a = reshape([(real(i, 8), i=1, lda*n)], [lda, n])
  b = reshape([(real(i*i, 8), i=1, lda*n)], [lda, n])
  c = reshape([(real(mod(7*i, 11), 8), i=1, 2*lda*n)], [lda, 2, n])
  call host(a, b, c, lda, n, s)
  print '(4f12.1)', s
  call sizes(-3, 2, k)
  print '(6i5)', k
  call sizes(2, -3, k)
  print '(6i5)', k
  call sizes(3, 5, k)
  print '(6i5)', k
end program bounds_of_host_arrays
