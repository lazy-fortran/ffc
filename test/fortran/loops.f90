! Loops with names, without end, with dummy and component variables, allocatable arrays.
module work
  implicit none
  private
  integer, allocatable :: store(:)
  integer, public :: count = 3
  public :: fill, sum_of, grow, state
  type :: state
    integer :: i
    integer, allocatable :: a(:)
  end type state
contains
  subroutine fill(n)
    integer, intent(in) :: n
    integer :: i
    if (allocated(store)) deallocate (store)
    allocate (store(n))
    do i = n, 1, -1
      store(i) = i*i
    end do
    count = count + size(store)
  end subroutine fill
  function sum_of(from, to) result(s)
    integer, intent(in) :: from, to
    integer :: s
    s = add(store(from:to)) + add(store)
  end function sum_of
  function add(a) result(s)
    integer, intent(in) :: a(:)
    integer :: s, i
    s = 0
    do i = 1, size(a)
      s = s + a(i)
    end do
  end function add
  subroutine grow(a, n)
    integer, allocatable, intent(inout) :: a(:)
    integer, intent(in) :: n
    integer, allocatable :: b(:), unused(:)
    integer :: i
    allocate (b(n))
    do i = 1, n
      b(i) = -i
    end do
    if (allocated(a)) then
      do i = 1, min(n, size(a))
        b(i) = a(i)
      end do
    end if
    if (allocated(unused)) stop 9
    call move_alloc(b, a)
    if (n == 3) return
    allocate (b(n*1000))
    b(n*1000) = 5
  end subroutine grow
end module work
program loops
  use work, only: fill, sum_of, grow, state, count
  implicit none
  external :: put_byte
  integer :: i, j, n
  type(state) :: s
  outer: do i = 1, 5
    do j = 1, 5
      if (j == 3) cycle outer
      if (i == 4) exit outer
      call show(10*i + j)
    end do
  end do outer
  call show(i)
  n = 0
  do
    n = n + 1
    if (mod(n, 2) == 0) cycle
    if (n > 6) exit
    call show(n)
  end do
  n = 5
  do i = n, n + 2
    n = 100
  end do
  call show(i + n)
  do while (n > 10)
    n = n/3
    if (n == 11) cycle
    call show(n)
  end do
  do i = 5, 1
    stop 3
  end do
  call show(i)
  call each(n)
  call show(n)
  do i = 1, 200
    call fill(i)
    call grow(s%a, i)
  end do
  call show(sum_of(2, 4))
  call show(count)
  call show(size(s%a) + s%a(200) + s%a(3))
  s%i = 3
  s%a(s%i) = 8
  call show(s%a(s%a(s%i) - 5))
  if (n > 0) then
    stop 7
  else if (n == 0) then
    stop 8
  end if
contains
  subroutine each(k)
    integer, intent(out) :: k
    do k = 10, 1, -4
      call show(k)
    end do
  end subroutine each
  subroutine show(k)
    integer, intent(in) :: k
    if (k < 0) call put_byte(ichar('-'))
    call digits(abs(k))
    call put_byte(10)
  end subroutine show
  recursive subroutine digits(k)
    integer, intent(in) :: k
    if (k > 9) call digits(k/10)
    call put_byte(ichar('0') + mod(k, 10))
  end subroutine digits
end program loops
