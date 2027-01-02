! Quotients and remainders of numbers with 64 bits on both sides of 2**32, and rounds of loops with steps that only the caller knows
module long_numbers
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
contains
  subroutine divide(a, b, q, r)
    integer(int64), intent(in) :: a, b
    integer(int64), intent(out) :: q, r
    q = a/b
    r = mod(a, b)
  end subroutine divide

  integer function rounds(first, last, step)
    integer, intent(in) :: first, last, step
    integer :: i
    rounds = 0
    do i = first, last, step
      rounds = rounds + 1
    end do
  end function rounds

  integer function total(a, first, last, step)
    integer, intent(in) :: a(:), first, last, step
    total = sum(a(first:last:step)) + 1000*size(a(first:last:step))
  end function total
end module long_numbers

program quotients_of_long_numbers
  use long_numbers
  integer(int64), parameter :: number(14) = [1_int64, -1_int64, 3_int64, -7_int64, 10_int64, 2147483647_int64, 2147483648_int64, &
    4294967295_int64, 4294967296_int64, -4294967297_int64, 99999999999_int64, huge(1_int64), -5_int64, -huge(1_int64) - 1_int64]
  integer, parameter :: step(5) = [1, -1, 3, -4, 20]
  integer(int64) :: q, r
  integer :: i, j, a(10)
  do i = 1, size(number)
    do j = 1, size(number)
      if (i == size(number) .and. number(j) == -1) cycle
      call divide(number(i), number(j), q, r)
      if (q*number(j) + r /= number(i)) print *, 'wrong', number(i), number(j), q, r
      print '(2(i0,1x))', q, r
    end do
  end do
  a = [(i*i, i = 1, 10)]
  do i = 1, 5
    print '(5(i0,1x))', rounds(1, 10, step(i)), rounds(10, 1, step(i)), rounds(5, 5, step(i)), total(a, 1, 10, step(i)), &
      total(a, 10, 1, step(i))
  end do
end program quotients_of_long_numbers
