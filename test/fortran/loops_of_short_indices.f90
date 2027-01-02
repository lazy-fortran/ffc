! Loops with an index of 32 bits that has a further use in each round: up, down, with steps, around 0 and without a round
module short_indices
  implicit none
contains
  subroutine fill(a, first, last, step, seen)
    integer, intent(inout) :: a(-40:)
    integer, intent(in) :: first, last, step
    integer, intent(out) :: seen
    integer :: i
    do i = first, last, step
      a(i) = ieor(a(i), i*3 + 1)
    end do
    seen = i
  end subroutine fill

  subroutine fill_up(a, first, last, seen)
    integer, intent(inout) :: a(-40:)
    integer, intent(in) :: first, last
    integer, intent(out) :: seen
    integer :: i
    seen = 0
    do i = first, last
      if (i == 7) a(i) = -1
      a(i) = a(i) + i
      seen = ieor(seen*5, i)
    end do
  end subroutine fill_up

  subroutine fill_down(a, first, last, seen)
    integer, intent(inout) :: a(-40:)
    integer, intent(in) :: first, last
    integer, intent(out) :: seen
    integer :: i
    seen = 0
    do i = first, last, -3
      a(i) = a(i) - 2*i
      seen = ieor(seen*5, i)
    end do
  end subroutine fill_down

  function rounds_of(n) result(rounds)               ! counts down by one and ends at zero or below
    integer, value :: n
    integer :: rounds
    rounds = 0
    do
      n = n - 1
      if (n <= 0) exit
      rounds = rounds + 1
      if (rounds > 50) exit
    end do
  end function rounds_of

  function signs_below(n) result(signs)              ! the three signs of n - 1
    integer, value :: n
    integer :: signs
    signs = 0
    n = n - 1
    if (n < 0) signs = signs + n
    if (n >= 0) signs = signs + 100*n
    if (n == 0) signs = signs + 7
  end function signs_below

  function fixed_rounds(a) result(total)
    integer, intent(in) :: a(:)
    integer :: total, i, j
    total = 0
    do i = 1, 9
      do j = 20, 2, -2
        total = ieor(total*3, a(j) + i*j)
      end do
    end do
  end function fixed_rounds
end module short_indices

program loops_of_short_indices
  use short_indices
  implicit none
  integer :: a(-40:40), seen, first, last, step
  a = [(first, first = 1, 81)]
  do step = -4, 4
    if (step == 0) cycle
    do first = -5, 5, 5
      do last = -9, 9, 6
        call fill(a, first, last, step, seen)
        write (*, '(4i5)', advance='no') first, last, step, seen
      end do
      print *
    end do
  end do
  do first = -8, 8, 4
    call fill_up(a, first, 9 - first, seen)
    print '(i12)', seen
    call fill_down(a, first, first - 10, seen)
    print '(i12)', seen
  end do
  print '(9i8)', a
  print '(8i5)', (rounds_of(first), first = -3, 4), (signs_below(first), first = -3, 4)
  print '(i12)', fixed_rounds(a(1:20))
end program loops_of_short_indices
