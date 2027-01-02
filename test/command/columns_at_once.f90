! matmul takes four columns at once. Each shape around a multiple of four against sums written out, with whole numbers, and for the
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
    do i = 1, n
      if (any(matmul(a(i, :), b) /= c(i, :)) .or. any(matmul(real(a(i, :)), real(b)) /= short(i, :))) error stop 'other rows'
    end do
    big = transpose(a)
    if (any(matmul(transpose(big) + 1, b) /= c + spread(sum(b, 1), 1, n))) error stop 'other product of an expression'
  end subroutine compare

  subroutine compare_complex(n, m, k)                ! also with one real matrix, whose products have two parts only
    integer, intent(in) :: n, m, k
    complex(dp) :: a(n, m), b(m, k), c(n, k), ordered, left, right
    complex(sp) :: short(n, k)
    integer :: i, j, l
    a = reshape([(cmplx(mod(7*i, 23) - 11, mod(3*i, 17) - 8, dp), i=1, n*m)], [n, m])
    b = reshape([(cmplx(mod(5*i, 19) - 9, mod(11*i, 13) - 5, dp), i=1, m*k)], [m, k])
    c = matmul(a, b)
    short = matmul(cmplx(a), cmplx(b))
    do j = 1, k
      do i = 1, n
        ordered = 0
        left = 0
        right = 0
        do l = 1, m
          ordered = ordered + a(i, l)*b(l, j)
          left = left + a(i, l)%re*b(l, j)
          right = right + conjg(a(i, l))*b(l, j)%im
        end do
        if (c(i, j) /= ordered .or. short(i, j) /= ordered) error stop 'other complex sum'
        c(i, j) = left
        short(i, j) = cmplx(right)
      end do
    end do
    if (any(matmul(a%re, b) /= c)) error stop 'other sum of real and complex numbers'
    if (any(matmul(conjg(a), b%im) /= short)) error stop 'other sum of complex and real numbers'
  end subroutine compare_complex

  subroutine check_order(m, k)                       ! a sum loses 1 beside 2**54, so another order gives another result
    integer, intent(in) :: m, k
    real(dp), parameter :: numbers(5) = [1.0_dp, 2.0_dp**54, 1.0_dp, -2.0_dp**54, 3.0_dp]
    real(dp) :: a(9, m), b(m, k), c(9, k), v(k)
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
        v = matmul(a(i, :), b)
        if (v(j) /= ordered) error stop 'other order of a row'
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
      call compare_complex(n, m, mod(n + m, 4) + 1)
    end do
    if (command_argument_count() > 0) call check_order(m, 3)         ! the command says that the order is that of the elements
  end do
  call compare(70, 33, 5)
  if (command_argument_count() > 0) call check_order(35, 2)
  print '(a)', 'columns at once are right'
end program columns_at_once
