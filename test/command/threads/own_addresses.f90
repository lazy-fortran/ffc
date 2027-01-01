! The pointer is private, so that the array at its address has the bounds of the array outside, but another place
program own_addresses
  implicit none
  call fill(3)
  print '(a)', 'right'
contains
  subroutine fill(n)
    integer, intent(in) :: n
    integer :: values(38), i
    character(len=n) :: words
    integer :: a, b
    pointer (p, a(n + 1)), (q, b(2:n, 0:n)), (r, words(2))
    values = 0
    !$omp parallel num_threads(2)
    !$omp parallel num_threads(2) private(p, q, r, values, i)
    values = 3
    p = loc(values)
    a = 1
    if (size(a) /= n + 1) error stop 1
    if (any(values(:n + 1) /= 1) .or. any(values(n + 2:) /= 3)) error stop 2
    q = loc(values(5))
    b = 2
    if (lbound(b, 1) /= 2 .or. ubound(b, 1) /= n .or. lbound(b, 2) /= 0 .or. ubound(b, 2) /= n) error stop 3
    if (any(values(5:12) /= 2) .or. values(13) /= 3) error stop 4
    r = loc(values(20))
    words(1) = 'abc'
    words(2) = 'def'
    if (len(words) /= n .or. words(2) // words(1) /= 'defabc') error stop 5
    !$omp end parallel
    !$omp end parallel
    if (any(values /= 0)) error stop 6
  end subroutine fill
end program own_addresses
