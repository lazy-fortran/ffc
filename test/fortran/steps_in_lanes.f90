! Loops whose places do not follow each other: every second number, parts of complex numbers, backwards, records. Each loop runs
! once for all rounds and once for each round alone, for all lengths
module loops_with_steps
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer, parameter :: dp = kind(1d0), most = 41, size_of = 4*most + 8, loops = 25
  type :: point
    real(dp) :: x, y, z
  end type point
  type :: memory
    real(dp) :: a(-4:size_of), b(-4:size_of), plane(0:size_of, 3)
    complex(dp) :: u(-2:size_of), v(-2:size_of), w(-2:size_of)
    type(point) :: p(-2:size_of)
    integer(int64) :: k(-2:size_of), m(-2:size_of)
  end type memory
contains
  subroutine fill(t)
    type(memory), intent(out) :: t
    integer :: i
    t%a = [(sin(1.3_dp*i), i = 1, size(t%a))]
    t%b = [(cos(0.7_dp*i), i = 1, size(t%b))]
    t%plane = reshape([(sin(0.3_dp*i*i), i = 1, size(t%plane))], shape(t%plane))
    t%u = [(cmplx(sin(2.1_dp*i), cos(0.9_dp*i), dp), i = 1, size(t%u))]
    t%v = [(cmplx(cos(1.1_dp*i), sin(0.4_dp*i), dp), i = 1, size(t%v))]
    t%w = [(cmplx(i, -2*i, dp), i = 1, size(t%w))]
    t%p%x = t%a(-4:size_of - 2)
    t%p%y = 2*t%b(-4:size_of - 2)
    t%p%z = 3
    t%k = [(7*i, i = 1, size(t%k))]
    t%m = [(mod(11*i, 64), i = 1, size(t%m))]
    t%m(2) = 3
  end subroutine fill

  subroutine run(t, loop, first, last, n)
    type(memory), intent(inout) :: t
    integer, intent(in) :: loop, first, last, n
    call work(loop, first, last, n, t%a, t%b, t%plane, t%u, t%v, t%w, t%p, t%k, t%m)
  end subroutine run

  subroutine work(loop, first, last, n, a, b, plane, u, v, w, p, k, m)
    integer, intent(in) :: loop, first, last, n
    real(dp), intent(inout) :: a(-4:size_of), b(-4:size_of), plane(0:size_of, 3)
    complex(dp), intent(inout) :: u(-2:size_of), v(-2:size_of), w(-2:size_of)
    type(point), intent(inout) :: p(-2:size_of)
    integer(int64), intent(inout) :: k(-2:size_of), m(-2:size_of)
    complex(dp), parameter :: f = (0.3_dp, -1.7_dp)
    integer :: i
    select case (loop)
    case (1)                                         ! red and black points
      do i = first, last
        plane(2*i, 2) = 0.25_dp*(plane(2*i - 1, 2) + plane(2*i + 1, 2) + plane(2*i, 1) + plane(2*i, 3) + 0.1_dp*a(2*i))
      end do
    case (2)
      do i = first, last
        u(i) = u(i) + f*v(i)
      end do
    case (3)
      do i = first, last
        w(i) = u(i)*v(i) - conjg(v(i))
      end do
    case (4)                                         ! only one part, and its neighbour stays
      do i = first, last
        u(i)%re = u(i)%re*v(i)%im + 2*v(i)%re - u(i)%im*v(i)%re
      end do
    case (5)
      do i = first, last
        a(n + 1 - i) = b(n + 1 - i)*b(n + 1 - i) + 2*b(i) + a(n + 1 - i)
      end do
    case (6)
      do i = first, last
        p(i)%x = p(i)%x + 0.1_dp*p(i)%y*(p(i)%y - 2*p(i)%z*(p(i)%x - 0.3_dp) + p(i)%z*p(i)%z*(0.7_dp - p(i)%y)*p(i)%y)
      end do
    case (7)                                         ! every second number into all
      do i = first, last
        b(i) = a(2*i)*a(2*i) + 0.5_dp*a(2*i + 1)*(a(2*i) - 3)
      end do
    case (8)                                         ! a result that the next round but one needs
      do i = first, last
        u(i) = u(i - 2)*0.5_dp + v(i)
      end do
    case (9)                                         ! a number that the next round changes
      do i = first, last
        u(i) = u(i + 1)*0.5_dp + v(i)*v(i)
      end do
    case (10)
      do i = first, last
        a(2*i) = a(2*i + 2)*b(i)*b(i) + 2*b(i)*(b(i) - 1)
      end do
    case (11)
      do i = first, last
        a(2*(n - i) + 2) = a(2*(n - i) + 2)*b(i)*(b(i) - 1)*(b(i) - 2)*(b(i) - 3)*(b(i) - 4)
      end do
    case (12)
      do i = first, last
        k(2*i) = ieor(k(2*i), m(2*i)) + 3*iand(m(2*i), 15_int64) - ior(k(2*i), 1_int64) + 5
      end do
    case (13)                                        ! both in the same array, with a distance that is not even
      do i = first, last
        a(2*i) = (a(2*i + 1)*a(2*i - 1) + a(2*i)*2)*a(2*i) + 1
      end do
    case (14)
      do i = first, last
        w(i) = cmplx(a(i)*b(i), a(i) - b(i), dp)
      end do
    case (15)
      do i = first, last
        a(i) = w(i)%re*w(i)%re + w(i)%im*w(i)%im
      end do
    case (16)
      do i = first, last
        b(i) = merge(u(i)%re, u(i)%im, v(i)%re > 0)*2 + v(i)%re
      end do
    case (17)
      do i = first, last
        w(i) = (u(i)*v(i) + f)*u(i) - v(i)
      end do
    case (18)
      do i = first, last
        w(i) = w(i) + u(i)*conjg(v(i))
      end do
    case (19)
      do i = first, last
        b(i) = real(v(i)*f*conjg(u(i)), dp) + a(i)
      end do
    case (20)
      do i = first, last
        w(i) = conjg(u(i))*v(i)*w(i)*u(i)*a(i)
      end do
    case (21)
      do i = first, last
        w(i) = (u(i) + v(i))*(u(i) - v(i)) + a(2*i)
      end do
    case (22)                                        ! from a table
      do i = first, last
        u(i) = u(i) + v(m(i))*w(i)
      end do
    case (23)                                        ! the counter as a number
      do i = first, last
        u(i) = (u(i) + i)*v(i) + w(i)*(0.5_dp*i - u(i))*v(i)
      end do
    case (24)                                        ! with a distance that is only known here
      do i = first, last
        w(i + n) = w(i) - u(i*int(m(2)))*v(i)
        w(i) = w(i) + u(i*int(m(2)))*v(i)
      end do
    case (25)                                        ! from a table of real numbers
      do i = first, last
        u(i) = u(i)*b(m(i))*a(m(i) + 1) - v(i)*(b(m(i)) + 2)
      end do
    end select
  end subroutine work

  function are_equal(s, t) result(answer)
    type(memory), intent(in) :: s, t
    logical :: answer
    answer = all(s%a == t%a) .and. all(s%b == t%b) .and. all(s%plane == t%plane) .and. all(s%u == t%u) .and. all(s%v == t%v) .and. &
             all(s%w == t%w) .and. all(s%p%x == t%p%x) .and. all(s%p%y == t%p%y) .and. all(s%p%z == t%p%z) .and. &
             all(s%k == t%k) .and. all(s%m == t%m)
  end function are_equal
end module loops_with_steps

program steps_in_lanes
  use loops_with_steps
  implicit none
  type(memory) :: s, t
  integer :: loop, n, i
  do loop = 1, loops
    do n = 0, most
      call fill(s)
      t = s
      call run(s, loop, 1, n, n)
      do i = 1, n
        call run(t, loop, i, i, n)
      end do
      if (are_equal(s, t)) cycle
      print *, 'loop', loop, 'with', n, 'rounds'
      stop 1
    end do
  end do
  print '(a)', 'steps are right'
end program steps_in_lanes
