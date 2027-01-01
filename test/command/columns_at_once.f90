! matmul takes four columns at once. Each shape around a multiple of four against sums written out, with whole numbers and, for the
! order of the sums, with numbers that lose their last digits
module products_of_matrices
  implicit none
  integer, parameter :: dp = kind(1d0), sp = kind(1e0)
contains
  subroutine compare(n, m, k)
    integer, intent(in) :: n, m, k
    real(dp) :: a(n, m), b(m, k), c(n, k), big(m, n), ordered
    real(sp) :: short(n, k)
    integer :: whole(n, k), i, j, l
    a = reshape([(mod(7*i, 23) - 11, i=1, n*m)], [n, m])
    b = reshape([(mod(5*i, 19) - 9, i=1, m*k)], [m, k])
    c = matmul(a, b)
    short = matmul(real(a), real(b))
    whole = matmul(nint(a), nint(b))
    do j = 1, k
      do i = 1, n
        ordered = 0
        do l = 1, m
          ordered = ordered + a(i, l)*b(l, j)
        end do
        if (c(i, j) /= ordered .or. short(i, j) /= ordered .or. whole(i, j) /= nint(ordered)) error stop 'other sum'
      end do
    end do
    do j = 1, k
      if (any(matmul(a, b(:, j)) /= c(:, j))) error stop 'other product with a vector'
    end do
    big = transpose(a)
    if (any(matmul(transpose(big) + 1, b) /= c + spread(sum(b, 1), 1, n))) error stop 'other product of an expression'
  end subroutine compare

  subroutine check_order(m, k)                       ! a sum loses 1 beside 2**54, so another order gives another result
    integer, intent(in) :: m, k
    real(dp), parameter :: numbers(5) = [1.0_dp, 2.0_dp**54, 1.0_dp, -2.0_dp**54, 3.0_dp]
    real(dp) :: a(9, m), b(m, k), c(9, k)
    real(dp), volatile :: ordered
    integer :: i, j, l
    do l = 1, m
      a(:, l) = [(numbers(mod(l*i + i/3, 5) + 1), i=1, 9)]
      b(l, :) = [(real(mod(l + j, 3) + 1, dp), j=1, k)]
    end do
    c = matmul(a, b)
    do j = 1, k
      do i = 1, 9
        ordered = 0
        do l = 1, m
          ordered = ordered + a(i, l)*b(l, j)
        end do
        if (c(i, j) /= ordered) error stop 'other order'
      end do
    end do
  end subroutine check_order
end module products_of_matrices

program columns_at_once
  use products_of_matrices
  implicit none
  integer :: n, m
  do m = 0, 10
    do n = 1, 9
      call compare(n, m, mod(n + m, 4) + 1)
    end do
    call check_order(m, 3)
  end do
  call compare(70, 33, 5)
  call check_order(35, 2)
  print '(a)', 'columns at once are right'
end program columns_at_once
