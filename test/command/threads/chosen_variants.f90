! declare variant and dispatch: which procedure a call calls. Prints right
module variants
  implicit none

contains

  integer function base(n)
    integer, intent(in) :: n
    !$omp declare variant(by_dispatch) match(construct={dispatch})
    !$omp declare variant(by_vendor) match(implementation={vendor(gnu)})
    !$omp declare variant(by_other_machine) match(construct={parallel}, device={arch(nvptx)})
    !$omp declare variant(in_parallel) match(construct={parallel}, user={condition(.true.)})
    !$omp declare variant(never) match(construct={parallel}, user={condition(score(1000): .false.)})
    base = n
  end function base

  integer function by_dispatch(n)
    integer, intent(in) :: n
    by_dispatch = 100 + n
  end function by_dispatch

  integer function by_vendor(n)
    integer, intent(in) :: n
    by_vendor = 200 + n
  end function by_vendor

  integer function by_other_machine(n)
    integer, intent(in) :: n
    by_other_machine = 300 + n
  end function by_other_machine

  integer function in_parallel(n)
    integer, intent(in) :: n
    in_parallel = 400 + n
  end function in_parallel

  integer function never(n)
    integer, intent(in) :: n
    never = 500 + n
  end function never
end module variants

program chosen_variants
  use variants
  implicit none
  integer :: i, a(6), seen
  a = 0
  a(1) = base(1)
  !$omp dispatch
  a(2) = base(base(1))
  do i = 3, 5
    !$omp dispatch nocontext(i > 4) novariants(i < 4)
    a(i) = base(i)
  end do
  seen = 0
  !$omp parallel num_threads(2) reduction(max: seen)
  seen = base(6)
  !$omp end parallel
  a(6) = seen
  if (all(a == [201, 201, 3, 104, 205, 406])) then
    print '(a)', 'right'
  else
    print *, a
  end if
end program chosen_variants
