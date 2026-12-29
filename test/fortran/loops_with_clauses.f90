! Variables of a procedure under a second name: shared and reduce of do concurrent
module loops_with_clauses_m
  implicit none
contains
  subroutine add_all(n, total)
    integer, intent(in) :: n
    integer, intent(inout) :: total
    integer :: l, i
    l = 0
    do concurrent (i = 1:n) reduce(+:l)
      l = l + i
    end do
    total = total + l
  end subroutine add_all

  subroutine largest(x, top, place)
    real(8), intent(in) :: x(:)
    real(8), intent(out) :: top
    integer, intent(out) :: place
    real(8) :: t
    integer :: i
    t = -1
    do concurrent (i = 1:size(x)) shared(x) reduce(max:t)
      t = max(t, x(i))
    end do
    top = t
    place = 0
    do i = 1, size(x)
      if (x(i) == t) place = i
    end do
  end subroutine largest

  subroutine fill(n, total)
    integer, intent(in) :: n
    integer, intent(out) :: total
    integer, allocatable :: list(:)
    integer :: fixed(4), i, k
    allocate (list(n))
    list = 1
    fixed = 1
    do concurrent (i = 1:n) shared(list, fixed) local(k)
      k = 2*i
      list(i) = list(i) + k
      if (i <= 4) fixed(i) = fixed(i) + k
    end do
    total = sum(list) + 1000*sum(fixed)
  end subroutine fill

  subroutine nested(n, total, last)
    integer, intent(in) :: n
    integer, intent(out) :: total, last
    integer :: i, j, s, k
    s = 0
    k = 5
    do concurrent (i = 1:n) reduce(+:s)
      do concurrent (j = 1:i) reduce(+:s) local_init(k)
        k = k + j
        s = s + k
      end do
    end do
    total = s
    last = k
  end subroutine nested
end module loops_with_clauses_m

program loops_with_clauses
  use loops_with_clauses_m
  implicit none
  integer :: total, place
  real(8) :: top
  total = 1
  call add_all(1000, total)
  print *, 'sum', total
  call largest([1.0d0, 7.5d0, 3.0d0], top, place)
  print '(a, f5.1, i3)', 'largest', top, place
  call fill(6, total)
  print *, 'fill', total
  call nested(4, total, place)
  print *, 'nested', total, place
end program loops_with_clauses
