! Averages of a component that a call has made, with other values alive across it
module averages_behind_calls_m
  implicit none
  integer, parameter :: dp = kind(1d0)
  type :: t
    real(dp), allocatable :: v(:), mu(:)
  end type t
contains
  subroutine grid(line, nv)
    type(t), intent(out) :: line
    integer, intent(in) :: nv
    integer :: i
    line%v = [(-5 + 10.0_dp*i/nv, i=0, nv)]
    line%mu = [1.0_dp, 2.0_dp]
  end subroutine grid
  subroutine go()
    type(t) :: line
    real(dp), allocatable :: v(:), f(:, :, :)
    integer :: i, nv, j, m
    real(dp) :: a
    do i = 1, 3
      a = i
      nv = 10*2**i
      call grid(line, nv)
      v = (line%v(2:) + line%v(:nv))/2
      allocate (f(nv, 2, 2))
      do m = 1, 2
        do j = 1, nv
          f(j, m, :) = exp(-(v(j) - 0.3_dp)**2/2 - line%mu(m)/(1 + a))/(1 + a)/sqrt(2*acos(-1.0_dp))
        end do
      end do
      print '(2f14.8)', sum(v), sum(f)
      print '(10f8.3)', v
      deallocate (f)
    end do
  end subroutine go
end module averages_behind_calls_m
program averages_behind_calls
  use averages_behind_calls_m
  call go()
end program averages_behind_calls
