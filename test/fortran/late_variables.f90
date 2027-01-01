! Local structures with initial values and allocatable components in procedures that often return in front of their first use
module plans
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  type :: part
    real(real64), allocatable :: w(:)
  end type part
  type :: plan
    integer :: n = 7, factor(40) = 3
    complex(real64), allocatable :: w(:)
    type(part) :: inner
  end type plan
  integer :: runs = 0
contains
  subroutine work(z, k, given)
    complex(real64), intent(inout) :: z(:)
    integer, intent(in) :: k
    type(plan), intent(in), optional :: given
    type(plan) :: own
    type(part) :: second
    if (size(z) < 1) return
    if (present(given)) then
      if (k == 2) return
      call double(given%n, z)
      return
    end if
    runs = runs + own%n + sum(own%factor)
    if (k == 3) return
    allocate (own%w(k), own%inner%w(k))
    own%w = k
    own%inner%w = 2*k
    own%n = own%n + 1                                ! the next call has the initial value again
    own%factor(k) = 0
    if (k == 4) return
    if (allocated(second%w)) print '(a)', 'the second one is left from the call before'
    allocate (second%w(3))
    second%w = k
    if (k == 5) return
    z = z + sum(own%w) + sum(own%inner%w) + sum(second%w)
  end subroutine work

  subroutine double(n, z)                            ! its argument has no gaps
    integer, intent(in) :: n
    complex(real64), intent(inout) :: z(n)
    z = z*2
  end subroutine double
end module plans

program late_variables
  use plans
  implicit none
  type(plan) :: g
  complex(real64) :: z(21)
  integer :: k, i
  z = [(cmplx(i, -i, real64), i=1, 21)]
  do i = 1, 100
    do k = 2, 7
      call work(z(1:7), k)
    end do
  end do
  call work(z(1:7), 1, g)
  call work(z(1:21:3), 1, g)
  call work(z(1:7), 2, g)
  call work(z(7:1:-1), 1, g)
  call work(z(1:0), 1)
  print '(i0)', runs
  print '(2f10.1)', z
end program late_variables
