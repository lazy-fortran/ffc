! A product serves the sums of several lanes, and one of its factors has a changed sign
program shared_products
  implicit none
  real :: x(4, 3, 8)
  integer :: i, j, k

  do concurrent (i = 1:8)
    block
      real :: w(4)
      call fill(w, 4)
      do concurrent (k = 1:4, j = 1:3)
        x(k, j, i) = w(k)*j + i
      end do
    end block
  end do
  do i = 1, 8
    do j = 1, 3
      do k = 1, 4
        if (nint(x(k, j, i)) /= merge(k, -k, mod(k, 2) == 1)*j + i) then
          print '(a,3i3,f8.1)', 'wrong:', k, j, i, x(k, j, i)
          stop 1
        end if
      end do
    end do
  end do
  print '(a)', 'ok'

contains

  pure subroutine fill(a, n)
    integer, intent(in) :: n
    real, intent(inout) :: a(n)
    integer :: k
    do concurrent (k = 1:n)
      a(k) = real(k)
    end do
    forall (k = n:1:-2) a(k) = -a(k)
  end subroutine fill

end program shared_products
