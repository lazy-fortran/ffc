module numbers
  use, intrinsic :: iso_c_binding, only: c_int, c_double
  implicit none
  private
  public :: twice, powers, by_c
  interface
    function by_c(n, x) bind(c, name='by_c') result(y)
      import :: c_int, c_double
      integer(c_int), value :: n
      real(c_double), intent(in) :: x
      real(c_double) :: y
    end function by_c
  end interface
contains
  integer(c_int) function twice(n) bind(c, name='twice')
    integer(c_int), value :: n
    twice = 2*n
  end function twice

  subroutine powers(x, n)                            ! the bits show whether they are rounded like those of gfortran
    real(c_double), intent(in) :: x
    integer, intent(in) :: n
    integer :: i
    do i = -n, n
      print '(z16.16)', x**i
    end do
    print '(3z17.16)', x**7, sinh(x), exp(x)
  end subroutine powers
end module numbers
