! sum, dot_product, norm2 and matmul for each length up to 40. The elements are whole numbers, so every order of the additions gives
! the same result, and loops with whole numbers find it
module exact_sums
  implicit none
  integer, parameter :: dp = kind(1d0)
  integer :: wrong = 0
contains
  subroutine check(name, is_right)
    character(len=*), intent(in) :: name
    logical, intent(in) :: is_right
    if (is_right) return
    wrong = wrong + 1
    print '(2a)', 'wrong: ', name
  end subroutine check

  subroutine compare_sums(n, step)
    integer, intent(in) :: n, step
    integer :: a(n*step), b(n*step), i, total, squares, products
    real(dp) :: x(n*step), y(n*step)
    real :: z(n*step)
    complex(dp) :: c(n*step), d
    total = 0
    squares = 0
    products = 0
    do i = 1, n*step
      a(i) = mod(37*i, 101) - 40
      b(i) = mod(29*i, 53) - 20
    end do
    do i = 1, n*step, step
      total = total + a(i)
      squares = squares + a(i)**2
      products = products + a(i)*b(i)
    end do
    x = a
    y = b
    z = real(a)
    c = cmplx(a, b, dp)
    call check('sum', nint(sum(x(::step))) == total)
    call check('sum of kind 4', nint(sum(z(::step))) == total)
    call check('sum of an expression', nint(sum(x(::step)*y(::step) + 1)) == products + n)
    call check('sum with mask', nint(sum(x(::step), mask=x(::step) > 0)) == sum(a(::step), mask=a(::step) > 0))
    call check('dot_product', nint(dot_product(x(::step), y(::step))) == products)
    call check('dot_product of two kinds', nint(dot_product(z(::step), y(::step))) == products)
    call check('norm2', abs(norm2(z(::step))**2 - squares) <= 1e-5*squares)
    d = sum(c(::step))
    call check('complex sum', nint(real(d)) == total .and. nint(aimag(d)) == sum(b(::step)))
    d = dot_product(c(::step), c(::step))
    call check('complex dot_product', nint(real(d)) == squares + sum(b(::step)**2) .and. nint(aimag(d)) == 0)
  end subroutine compare_sums

  subroutine compare_products(rows, inner, columns)
    integer, intent(in) :: rows, inner, columns
    integer :: a(rows, inner), b(inner, columns), c(rows, columns), i, j, k
    real(dp) :: x(rows, inner), y(inner, columns), z(rows, columns), wide(2*rows, inner)
    real :: s(rows, inner)
    c = 0
    do j = 1, inner
      do i = 1, rows
        a(i, j) = 3*i - 5*j + i*j
      end do
    end do
    do j = 1, columns
      do i = 1, inner
        b(i, j) = 7*j - 2*i - i*j
      end do
    end do
    do i = 1, rows
      do j = 1, columns
        do k = 1, inner
          c(i, j) = c(i, j) + a(i, k)*b(k, j)
        end do
      end do
    end do
    x = a
    y = b
    s = real(a)
    wide = 0
    wide(::2, :) = x
    call check('matmul of whole numbers', all(matmul(a, b) == c))
    z = matmul(x, y)
    call check('matmul', all(nint(z) == c))
    z = matmul(s, y)
    call check('matmul of two kinds', all(nint(z) == c))
    z = matmul(wide(::2, :), y)
    call check('matmul of a section', all(nint(z) == c))
    z = transpose(matmul(transpose(y), transpose(x)))
    call check('matmul of transposed ones', all(nint(z) == c))
    z = matmul(x + 1, y) - matmul(0*x + 1, y)
    call check('matmul of expressions', all(nint(z) == c))
    if (columns < 1 .or. rows < 1) return
    call check('matrix and vector', all(nint(matmul(x, y(:, 1))) == c(:, 1)))
    call check('vector and matrix', all(nint(matmul(x(1, :), y)) == c(1, :)))
  end subroutine compare_products
end module exact_sums

program sums_in_lanes
  use exact_sums
  implicit none
  integer :: n
  do n = 0, 40
    call compare_sums(n, 1)
    call compare_sums(n, 3)
  end do
  do n = 0, 9
    call compare_products(n, 4, 3)
    call compare_products(5, n, 2)
    call compare_products(3, 6, n)
    call compare_products(n + 9, 11, 7)
  end do
  if (wrong == 0) print '(a)', 'sums in lanes are right'
end program sums_in_lanes
