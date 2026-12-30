! Loops that write places at distances known only when they run, against the same loops round by round. Signs of zeros and numbers
program loops_of_places
  implicit none
  integer, parameter :: n = 40
  real(8) :: a(-20:n + 20), b(-20:n + 20), x(6)
  real(4) :: s(9), t(9)
  integer :: i, first, second, wrong
  wrong = 0
  do second = -9, 9
    do first = -9, 9
      do i = -20, n + 20
        a(i) = i*0.5d0 + first
      end do
      b = a
      call push(a(-20:), 20, first, second, n)
      call push_slowly(b(-20:), 20, first, second, n)
      if (any(a /= b)) wrong = wrong + 1
      call turn(a(-20:), 20, first, n)
      call turn_slowly(b(-20:), 20, first, n)
      if (any(a /= b)) wrong = wrong + 1
    end do
  end do
  print '(a, i0)', 'different: ', wrong
  s = [0.0, -0.0, 1.5, -2.5, huge(1.0), -tiny(1.0), 3.0, 0.0, -0.0]
  do i = 1, 9
    t(i) = -s(i)
  end do
  print '(9f5.1)', sign(1.0, t)
  print '(l1)', all(t == -1*s)
  x = [0d0, -0d0, 7d0, -8d0, 0d0, 1d300]
  do i = 1, 6
    x(i) = -x(i)
  end do
  print '(6f5.1)', sign(1d0, x)
contains
  subroutine push(a, at, first, second, n)           ! three places, all written and read
    real(8), intent(inout), contiguous :: a(:)
    integer, intent(in) :: at, first, second, n
    integer :: i
    do i = 1, n
      a(at + i) = 0.5d0*a(at + i + first) - a(at + i)
      a(at + i + first) = a(at + i + second) + 0.25d0*a(at + i)
      a(at + i + second) = -a(at + i + first)
    end do
  end subroutine push
  subroutine push_slowly(a, at, first, second, n)
    real(8), intent(inout), volatile :: a(:)
    integer, intent(in) :: at, first, second, n
    integer :: i
    do i = 1, n
      a(at + i) = 0.5d0*a(at + i + first) - a(at + i)
      a(at + i + first) = a(at + i + second) + 0.25d0*a(at + i)
      a(at + i + second) = -a(at + i + first)
    end do
  end subroutine push_slowly
  subroutine turn(a, at, first, n)                   ! written first, then read: the question has to hold for both orders
    real(8), intent(inout), contiguous :: a(:)
    integer, intent(in) :: at, first, n
    integer :: i
    do i = 1, n
      a(at + i) = a(at + i + first) + 1
      a(at + i + first) = 2*a(at + i)
    end do
  end subroutine turn
  subroutine turn_slowly(a, at, first, n)
    real(8), intent(inout), volatile :: a(:)
    integer, intent(in) :: at, first, n
    integer :: i
    do i = 1, n
      a(at + i) = a(at + i + first) + 1
      a(at + i + first) = 2*a(at + i)
    end do
  end subroutine turn_slowly
end program loops_of_places
