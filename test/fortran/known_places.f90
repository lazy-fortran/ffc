! Variables whose address is known elsewhere, in loops that load and store them: ways out, conditions, neighbours and addresses
module places_of_module
  implicit none
  integer :: total = 0, last = -1
  real(8) :: field(6) = [1d0, 2d0, 3d0, 4d0, 5d0, 6d0]
contains
  subroutine note(n, x)
    integer, intent(inout) :: n
    real(8), intent(inout) :: x
    print '(i0, 1x, f0.3)', n, x
    n = n + 1
    x = x/2
  end subroutine note
  subroutine count_up(a, limit)
    integer, intent(in) :: a(:), limit
    integer :: i
    do i = 1, size(a)
      if (total > limit) return                      ! total is stored although the loop ends early
      total = total + a(i)
      if (a(i) == 5) last = i
    end do
  end subroutine count_up
  subroutine add_to_first(b, n)                      ! b(1) is read by the loop at i = 1 and stored in each round
    integer, intent(in) :: n
    real(8), intent(inout) :: b(n)
    integer :: i
    do i = n, 1, -1
      b(1) = b(1) + b(i)
    end do
  end subroutine add_to_first
end module places_of_module

program known_places
  use places_of_module
  implicit none
  integer :: n, i, k, small(4), numbers(8)
  real(8) :: x, y
  integer, pointer :: p
  integer, target :: aim
  n = 0
  x = 1
  numbers = [3, 5, 2, 5, 9, 1, 5, 4]
  call note(n, x)
  outer: do k = 1, 5
    do i = 1, 8
      n = n + numbers(i)
      if (n > 60) exit outer
      if (mod(n, 7) == 0) cycle outer
      x = x + 0.25d0*i
    end do
  end do outer
  call note(n, x)
  print '(2(i0, 1x))', k, i
  y = -1
  do i = 1, 8
    if (numbers(i) > y) y = numbers(i)               ! stored only sometimes
  end do
  call note(n, y)
  do i = 1, 0
    y = 100
  end do
  print '(f0.3)', y
  call count_up(numbers, 1000)
  print '(2(i0, 1x))', total, last
  call count_up(numbers, 40)
  print '(2(i0, 1x))', total, last
  call add_to_first(field, 6)
  print '(6(f0.1, 1x))', field
  small = 1
  do i = 1, 4
    small(2) = small(2) + small(i)                   ! round 2 reads what round 1 has stored
  end do
  print '(4(i0, 1x))', small
  aim = 1
  p => aim
  do i = 1, 5
    aim = aim + 1
    p = p*2                                          ! the same memory
  end do
  print '(i0)', aim
  call neighbours
contains
  subroutine neighbours                              ! loops of few rounds: each element is a place of its own
    real :: q(8), f(8), g(8)
    integer :: s, i
    f = -1
    g = 0
    do i = 1, 8
      q(i) = i*i
    end do
    do s = 1, 3
      do i = 1, 7
        f(i) = q(i + 1) - q(i)
      end do
      do i = 2, 7
        g(i) = g(i) + 0.25*(f(i) - f(i - 1)) + f(i)
      end do
      q = 2*q
    end do
    print '(8(f0.1, 1x))', g
    print '(8(f0.1, 1x))', q
  end subroutine neighbours
end program known_places
