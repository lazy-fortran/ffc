module factors                                       ! calculated when the library is loaded
  implicit none
  double precision, parameter :: two = sqrt(4.0d0)
  double precision, save :: one = 10.0d0**0
  integer, save :: zero(3)
  data zero /3*0/
end module factors

subroutine add(n, x, total)
  integer, intent(in) :: n
  double precision, intent(in) :: x
  double precision, intent(out) :: total
  total = n + x
end subroutine add

double precision function twice_as_much(x)
  use factors, only: two, one, zero
  double precision, intent(in) :: x
  twice_as_much = two*x*one + sum(zero)
end function twice_as_much

subroutine show(text, n)
  character(len=*), intent(in) :: text
  integer, intent(in) :: n
  if (text /= 'from C' .or. n /= 2) stop 2
end subroutine show
