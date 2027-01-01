! Procedures that call themselves and then only return. A jump can take the place of these calls: operands in another order, the address of
! a local variable, a result with a calculation behind the call
module lists
  implicit none
  type :: node
    integer :: v = 0
    type(node), pointer :: n => null()
  end type node
contains
  recursive function gcd_(a, b) result(g)
    integer, intent(in) :: a, b
    integer :: g
    if (b == 0) then
      g = a
    else
      g = gcd_(b, mod(a, b))
    end if
  end function gcd_

  recursive function summed(n, s) result(r)
    integer(8), value :: n
    real(8), value :: s
    real(8) :: r
    if (n == 0) then
      r = s
    else
      r = summed(n - 1, s + n*0.5d0)
    end if
  end function summed

  recursive subroutine swapped(a, b, n, x, y)
    integer, value :: a, b, n
    integer, intent(out) :: x, y
    if (n == 0) then
      x = a; y = b
      return
    end if
    call swapped(b, a, n - 1, x, y)
  end subroutine swapped

  recursive subroutine own(n, p, t)
    integer, value :: n
    integer, intent(in) :: p
    integer, intent(inout) :: t
    integer :: q
    q = n*p
    t = mod(t*3 + q, 1000)
    if (n == 0) return
    call own(n - 1, q, t)
  end subroutine own

  recursive subroutine append(l, v)
    type(node), pointer, intent(inout) :: l
    integer, intent(in) :: v
    if (.not. associated(l)) then
      allocate(l); l%v = v
    else
      call append(l%n, v)
    end if
  end subroutine append

  recursive function last(l) result(v)
    type(node), pointer, intent(in) :: l
    integer :: v
    if (.not. associated(l%n)) then
      v = l%v
    else
      v = last(l%n)
    end if
  end function last

  recursive function is_even(n) result(even)
    integer, value :: n
    logical :: even
    even = .true.
    if (n == 0) return
    even = .not. is_even(n - 1)
  end function is_even
end module lists
program tail_calls
  use lists
  implicit none
  type(node), pointer :: l => null()
  integer :: i, x, y, t
  if (gcd_(1071, 462) /= 21 .or. gcd_(17, 5) /= 1) error stop 'operands of the next call in another order'
  if (abs(summed(10000_8, 0.0d0) - 25002500.0d0) > 0) error stop 'sum'
  call swapped(1, 2, 10001, x, y)
  if (x /= 2 .or. y /= 1) error stop 'exchange'
  t = 1
  call own(5, 2, t)
  if (t /= 519) error stop 'the address of a local variable'
  do i = 1, 300
    call append(l, i*i)
  end do
  if (last(l) /= 90000) error stop 'list'
  if (is_even(7) .or. .not. is_even(8)) error stop 'a calculation behind the call'
end program tail_calls
