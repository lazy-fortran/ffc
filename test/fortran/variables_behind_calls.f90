! What a called procedure can change and what it cannot: arguments, parts of arguments, targets that a pointer kept, variables of the
! procedure around it, results in memory, copies of arguments
module others
  implicit none
  type table
    real, allocatable :: v(:)
    integer :: n = 0
  end type table
  integer, pointer :: kept => null()
  integer, pointer :: row(:) => null()
  integer :: count = 0
contains
  subroutine keep(x)
    integer, intent(in), target :: x
    kept => x
  end subroutine keep

  subroutine keep_all(x)
    integer, intent(in), target :: x(:)
    row => x
  end subroutine keep_all

  subroutine change()
    if (associated(kept)) kept = kept + 1
    if (associated(row)) row = row*2
    count = count + 1
  end subroutine change

  pure subroutine both(x, y, z)
    integer, intent(in) :: x
    integer, intent(inout) :: y
    integer, intent(out) :: z
    y = y + x
    z = 2*y
  end subroutine both

  pure subroutine fill(a, n)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: n
    a(1) = a(1) + n
    a(size(a)) = n
  end subroutine fill

  pure subroutine set(t, n)
    type(table), intent(inout) :: t
    integer, intent(in) :: n
    if (allocated(t%v)) deallocate (t%v)
    allocate (t%v(n), source=real(n))
    t%n = n
  end subroutine set

  pure function three(n) result(r)
    integer, intent(in) :: n
    integer :: r(3)
    r = [n, n + 1, n + 2]
  end function three
end module others

program variables_behind_calls
  use others
  integer, target :: t, all_of(4)
  integer :: a, b, c, d(6), e(3), i
  type(table) :: one, two
  t = 1
  all_of = [1, 2, 3, 4]
  call keep(t)
  call keep_all(all_of)
  call change()
  print *, t, all_of, count
  t = t + 10
  all_of(2) = 7
  call change()
  print *, t, all_of, count
  a = 1
  b = 2
  c = 3
  call both(a, b, c)
  print *, a, b, c
  call both(b, c, a)
  print *, a, b, c
  d = [1, 2, 3, 4, 5, 6]
  call fill(d, 7)
  print *, d
  call fill(d(1:6:2), 8)
  print *, d
  call fill(d(6:2:-2), d(1))
  print *, d
  call set(one, 3)
  two = one
  print *, size(one%v), one%v, two%n
  call set(one, 2)
  print *, size(one%v), one%v, size(two%v), one%n + two%n
  e = three(4)
  print *, e
  e = three(e(2)) + e
  print *, e
  do i = 1, 3
    call inner(i)
    call both(a, b, e(i))
    print *, a, b, c, e
  end do
contains
  subroutine inner(k)
    integer, intent(in) :: k
    a = a + k
    c = c*2
    e(1) = e(1) - k
  end subroutine inner
end program variables_behind_calls
